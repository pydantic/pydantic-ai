"""The live panel: transcript and pinned editor, inline until they fill the terminal, then on the alternate screen."""

import asyncio
import io
import math
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from threading import Thread
from typing import IO

from termflow.ansi.utils import visible_length
from termflow.live import Rect, ScreenBuffer, render_diff
from termflow.tui.layout import truncate

from pydantic_ai_pax.config.input_bindings import KeyboardLabels
from pydantic_ai_pax.ui.browser import open_browser
from pydantic_ai_pax.ui.control_hints import ControlHints, scrolled_hint
from pydantic_ai_pax.ui.prompt.code_pan import ELLIPSIS, CodeRow, CodeRun
from pydantic_ai_pax.ui.prompt.prompt_selection import (
    LEFT,
    MOTION,
    WHEEL_DOWN,
    WHEEL_LEFT,
    WHEEL_RIGHT,
    WHEEL_UP,
    MouseReport,
    PaintedLink,
    Selection,
    cells_text,
    flow_rows,
    in_word,
    link_at,
    mouse_report,
    paint_row,
    url_at,
    widen,
)
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock, Render, TranscriptBuffer, TranscriptDecoder
from pydantic_ai_pax.ui.prompt.source_span import SelectedSpan, source_span
from pydantic_ai_pax.ui.prompt.text_clipboard import copy_text
from pydantic_ai_pax.ui.prompt.transcript_view import TranscriptView
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.terminal_osc import recolours, scan_terminal_controls

ENTER = '\x1b[?1049h\x1b[?25l\x1b[?7l'
"""Alternate screen, hidden cursor, and no autowrap, which `render_diff` assumes."""
LEAVE = '\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l'
KEYS_ON = '\x1b[?2004h\x1b[>4;1m\x1b[>5u'
"""Bracketed paste, xterm modified keys, and Kitty disambiguation with alternate keys.

The inline panel leaves the mouse to the terminal, so its own selection and scrollback keep working.
"""
MODES_ON = '\x1b[?2004h\x1b[>4;1m\x1b[>5u\x1b[?1000h\x1b[?1002h\x1b[?1006h'
"""`KEYS_ON` plus SGR mouse buttons and drags.

Kitty keeps a flag stack per screen, so these are pushed after `ENTER` and popped before `LEAVE`.
"""
MODES_OFF = '\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[<u\x1b[>4;0m\x1b[?2004l'
INLINE_ON = '\x1b[?25l\x1b[?7l'
"""Hidden cursor and no autowrap for the inline panel, so each row takes exactly one terminal row."""
INLINE_OFF = '\x1b[0m\x1b[?7h\x1b[?25h'
FRAME_INTERVAL = 1 / 60
"""Writes repaint at most this often; the editor's refresh loop paints what is left."""
MAX_HELD_OSC = 4096
"""An unterminated control longer than this is malformed and dropped, as the transcript does."""
_PAGE_UP = ControlHints(context='transcript').hint('page-up').keys
_PAGE_DOWN = ControlHints(context='transcript').hint('page-down').keys
TRANSCRIPT_KEYS = frozenset({*_PAGE_UP, *_PAGE_DOWN, 'mouse'})
"""Decoded keys that scroll the transcript or select painted text rather than act as widget input."""
WHEEL_ROWS = 3
WHEEL_COLUMNS = 4
ARROW_COLUMNS = 8
"""Cells one click on a code block's scrollbar arrow pans."""
_PAN_STEPS = {
    (WHEEL_LEFT, False): -WHEEL_COLUMNS,
    (WHEEL_LEFT, True): -WHEEL_COLUMNS,
    (WHEEL_UP, True): -WHEEL_COLUMNS,
    (WHEEL_RIGHT, False): WHEEL_COLUMNS,
    (WHEEL_RIGHT, True): WHEEL_COLUMNS,
    (WHEEL_DOWN, True): WHEEL_COLUMNS,
}
"""Cells each wheel button, with or without Shift, pans the code under it."""


def open_in_browser(url: str) -> None:
    """Open `url` without stalling input on a slow browser launch."""
    Thread(target=open_browser, args=(url,), daemon=True).start()


class PromptSurface(io.StringIO):
    """Own the terminal: every write lands in the transcript, and frames show it.

    The panel starts inline, below the output already in the terminal's scrollback, and grows
    with the transcript. Once it would fill the terminal, or the terminal narrows, widens or shrinks, it moves
    to the alternate screen for good; setting `full_screen` first starts there.
    There, frames are a termflow.live `ScreenBuffer`: the transcript view fills the rows above the editor's,
    and `render_diff` sends only changed cells. Nothing scrolls the terminal, so a resize, a theme
    change, or a closed menu repaints from the transcript. `restore` prints what the terminal's own
    scrollback has not seen yet.
    """

    def __init__(
        self,
        *,
        output: IO[str],
        size: Callable[[], tuple[int, int]],
        clock: Callable[[], float] = time.monotonic,
        transcript: TranscriptBuffer | None = None,
        open_url: Callable[[str], object] = open_in_browser,
        keyboard_labels: Callable[[], KeyboardLabels] = lambda: 'neutral',
    ) -> None:
        """Bind terminal IO and injectable geometry/time sources."""
        super().__init__()
        self.output = output
        self.size = size
        self.clock = clock
        self.open_url = open_url
        self.keyboard_labels = keyboard_labels
        self.transcript = transcript if transcript is not None else TranscriptBuffer()
        self.view = TranscriptView(self.transcript)
        self._lock = self.transcript.lock
        self._rows: tuple[str, ...] = ()
        self._previous: ScreenBuffer | None = None
        self._live = False
        """Painted since opening, so writes repaint."""
        self._screen = False
        self.full_screen = False
        """Paint on the alternate screen, from the next frame on; set it before the first to start there.

        The inline panel sets it once it would fill the terminal or the width changes, and it stays set.
        """
        self._inline_rows: int = 0
        """How many main-screen rows the inline panel occupies, ending at the cursor's row."""
        self._wipe = False
        """`clear` left the inline panel's earlier output on screen; its next erase clears the screen."""
        self._modes = False
        self._holds = 0
        self._dirty = False
        self._painted_at = -math.inf
        self._partial = False
        self._held = ''
        """The start of a control split across writes, kept until its terminator arrives."""
        self.selection = Selection()
        self._frame: ScreenBuffer | None = None
        """The cells last painted, which a selection copies from."""
        self._links: list[PaintedLink] = []
        """The hyperlinks last painted in the pinned rows, which the shell writes, so a click opens them.

        The transcript's are left out: a model's `[label](url)` hides where it goes, so only a URL shown as text opens.
        """
        self._transcript_rows = 0
        """How many of the frame's top rows show the transcript."""
        self._joins: tuple[bool, ...] = ()
        """The transcript's `joins()` for the frame, for a selection or a click.

        Read when the frame paints, since output before the next paint can change the rows.
        """
        self._code_rows: dict[int, CodeRow] = {}
        """The panned code and scrollbars in the frame, by row, for a selection or a pan."""
        self._thumb: tuple[CodeRun, int] | None = None
        """The scrollbar whose thumb the left button holds, and where in the thumb it was pressed."""
        self._hint_on_transcript = False
        """Whether the scroll hint covers the last transcript row, as when no editor rule is pinned."""
        self._select_pinned = False
        """Whether a drag or multi-click can also highlight and copy pinned rows, not only the transcript."""
        self._paint_scheduled = False
        self._paint_delayed = False
        """A paint waits for the frame interval to end; see `changed`."""
        self._painted_as: tuple[int, int, str] | None = None
        """The geometry and theme of the last frame; transcript rows wrap and colour by both."""

    def isatty(self) -> bool:
        """Preserve Rich and Termflow terminal detection."""
        return self.output.isatty()

    def resize_notice(self) -> None:
        """Repaint every cell next frame."""
        with self._lock:
            self._previous = None
            self._thumb = None
            self.selection.clear()

    @contextmanager
    def held(self, *, leave_screen: bool = True) -> Generator[None]:
        """Stop painting while another widget owns the terminal; writes still reach the transcript.

        Full-screen widgets enter the alternate screen themselves and leave it for the main one,
        so the panel steps out first (erasing its inline rows) and paints again on its next frame.
        An inline widget that paints through this surface keeps it on screen with `leave_screen=False`,
        and its `release` shows once the last hold ends. Holds nest.
        """
        with self._lock:
            self._holds += 1
            if leave_screen:
                self._leave()
        try:
            yield
        finally:
            with self._lock:
                self._holds -= 1
                if not leave_screen:
                    self.refresh()

    def write(self, text: str) -> int:
        """Record output and repaint, forwarding palette controls to the terminal.

        A write of controls alone repaints on the next frame instead of now: a palette change
        arrives as several writes, and a frame painted between them would split the sequence.
        A title or progress update repaints nothing.
        """
        with self._lock:
            controls, content, self._held = scan_terminal_controls(self._held + text)
            if len(self._held) > MAX_HELD_OSC:
                self._held = ''
            for control in controls:
                self.output.write(control)
            if controls:
                self.output.flush()
            recoloured = any(map(recolours, controls))
            if recoloured:
                # Every cell's colours changed, so the next frame repaints them all.
                self._previous = None
            if content:
                self.transcript.write(content)
                self._partial = not content.endswith('\n')
                self.changed()
            elif recoloured:
                self._dirty = True
        return len(text)

    def changed(self) -> None:
        """Note new transcript content, painting now, or once the frame interval ends if the last frame was too recent."""
        with self._lock:
            self._dirty = True
            wait = FRAME_INTERVAL - (self.clock() - self._painted_at)
            if wait <= 0:
                self.refresh()
            else:
                self._paint_later(wait)

    def refresh(self) -> None:
        """Paint output that arrived since the last frame, unless another widget owns the screen."""
        with self._lock:
            if self._dirty and self._live and not self._holds:
                self._paint()

    def flush(self) -> None:
        """Flush without painting; the frame rate is the surface's own."""
        with self._lock:
            self.output.flush()

    async def drain(self) -> None:
        """Settle an incomplete transcript line before a turn/menu boundary."""
        if self._partial:
            self.write('\n')

    def markdown(
        self, *, render: Render, width: int, streaming: bool = False, expanded: Render | None = None
    ) -> MarkdownBlock:
        """Start a Markdown part that renders again for a new width or theme; see `MarkdownBlock` for `streaming` and `expanded`."""
        with self._lock:
            return self.transcript.markdown(render=render, width=width, streaming=streaming, expanded=expanded)

    def toggle_details(self) -> bool:
        """Expand or collapse the output of every finished command in the transcript, for Ctrl+O; returns whether they are expanded.

        The terminal's scrollback cannot change, so results already printed there move the panel to
        the alternate screen, which paints them from the transcript.
        """
        with self._lock:
            expanded = self.transcript.toggle_details()
            self.full_screen = self.full_screen or self.transcript.printed_details()
            self.selection.clear()
            self._dirty = True
        return expanded

    def clear(self, *, keep_current: bool = False) -> None:
        """Forget the transcript and repaint every cell next frame, clearing the screen under an inline panel; see `TranscriptBuffer.clear`."""
        with self._lock:
            self._wipe = not self.full_screen
            self.transcript.clear(keep_current=keep_current)
            self.view.follow()
            self._partial = self._partial and keep_current
            self._previous = None
            self.selection.clear()
            self._dirty = True

    def scroll(self, rows: int) -> None:
        """Scroll the transcript back (positive) or forward (negative)."""
        with self._lock:
            self.view.scroll(rows)
            self.selection.clear()
            self._dirty = True
        self._paint_soon()

    def transcript_key(self, key: str, data: str = '') -> str | None:
        """Page, wheel, pan code, select, or click a URL for one of `TRANSCRIPT_KEYS`; return the text a selection copied.

        Reporting the wheel stops most terminals from selecting text themselves, so a left-button
        drag, double-click, or triple-click highlights cells here and its release copies them to the
        clipboard. It also stops them opening links on Cmd/Ctrl+click, and mouse reports cannot say
        Cmd was held, so a click without a drag on a status row link, or on a URL the transcript shows
        as text, opens it here; the second click of a double-click selects instead.
        """
        if key != 'mouse':
            self.scroll(self.page if key in _PAGE_UP else -self.page)
            return None
        report = mouse_report(data)
        if report is None or self._wheel(report):
            return None
        with self._lock:
            clicked = report.released and report.button == LEFT and self.selection.held and self.selection.head is None
            if self.selection.feed(report, now=self.clock()) and self._frame is not None:
                text = self.selection.text(
                    self._frame,
                    rows=self._frame.height if self._select_pinned else self._transcript_rows,
                    joins=self._selection_joins(),
                    code=self._code_rows,
                )
                if text.strip():
                    copy_text(text, output=self.output)
                    return text
            elif clicked and self._frame is not None and (url := self._url_at(report.cell)):
                self.open_url(url)
            else:
                self._dirty = True
        self._paint_soon()
        return None

    def _wheel(self, report: MouseReport) -> bool:
        """Scroll the transcript or pan code for `report`; `False` for one that does neither, such as a drag over text."""
        with self._lock:
            panned = self._hold_thumb(report) or self._pan(report)
        if panned:
            self._paint_soon()
        elif report.button in (WHEEL_UP, WHEEL_DOWN):
            self.scroll(WHEEL_ROWS if report.button == WHEEL_UP else -WHEEL_ROWS)
        else:
            return False
        return True

    def _hold_thumb(self, report: MouseReport) -> bool:
        """Drag the scrollbar thumb the left button holds, or let go of it; `False` when `report` is not about it."""
        if self._thumb is None or report.button not in (LEFT, LEFT | MOTION):
            return False
        run, grab = self._thumb
        if report.button == LEFT | MOTION:
            run.drag_to(report.cell[1] - grab)
            self._dirty = True
            return True
        self._thumb = None
        # A press here means the release was lost, so it starts over.
        return report.released

    def _pan(self, report: MouseReport) -> bool:
        """Pan the code block under `report`; `False` for a report that pans nothing.

        A sideways wheel, or Shift with a vertical one, pans over the code or its scrollbar, and the left
        button on the scrollbar pans as `_press_bar` says.
        """
        row, column = report.cell
        code = self._code_rows.get(row) if row < self._transcript_rows - self._hint_on_transcript else None
        step = _PAN_STEPS.get((report.button, report.shift), 0)
        if code is None:
            return report.button in (WHEEL_LEFT, WHEEL_RIGHT)  # A sideways wheel moves nothing else.
        if code.line is None and report.button == LEFT and not report.released:
            self._press_bar(code.run, column)
        elif step:
            code.run.scroll_to(code.run.offset + step)
        else:
            return False
        self.selection.clear()
        self._dirty = True
        return True

    def _press_bar(self, run: CodeRun, column: int) -> None:
        """Step on an arrow; elsewhere hold the thumb, moving it under the pointer first."""
        if direction := run.arrow(column):
            run.scroll_to(run.offset + direction * ARROW_COLUMNS)
            return
        if column not in run.thumb:
            run.drag_to(column - len(run.thumb) // 2)
        # At an end of the track the thumb can stop short of the pointer.
        self._thumb = (run, max(0, min(column - run.thumb.start, len(run.thumb) - 1)))

    def selected_spans(self) -> list[SelectedSpan]:
        """For each assistant text part under the selection, the part and the selected range of its source.

        A part whose selected words cannot be found in its source, or that is still streaming, is left out.
        """
        with self._lock:
            if self._frame is None:
                return []
            width = self._frame.width
            joins = self._selection_joins()
            span = self.selection.span(self._frame, rows=self._transcript_rows, joins=joins)
            if not span:
                return []
            whole = self.selection.whole(span)
            span = widen(self._frame, span, rows=self._transcript_rows, joins=joins, within=in_word)
            shown = self.view.shown[: self._transcript_rows]
            frame_rows: dict[int, list[int]] = {}
            for row in range(span.start // width, min((span.stop - 1) // width + 1, len(shown))):
                frame_rows.setdefault(shown[row][0], []).append(row)
            spans: list[SelectedSpan] = []
            for item, rows in frame_rows.items():
                part = self.transcript.part(item)
                if part is None:
                    continue
                top = next(row for row, (shown_item, _) in enumerate(shown) if shown_item == item)
                start, stop = max(span.start, rows[0] * width), min(span.stop, (rows[-1] + 1) * width)
                preceding = self._rendered_above(
                    self._frame, item, row=shown[top][1], through=range(top * width, start), joins=joins
                )
                found = source_span(
                    part.content,
                    selected=cells_text(
                        self._frame, range(start, stop), joins=joins, code=self._code_rows, whole=whole
                    ),
                    preceding=preceding,
                )
                if found is not None:
                    spans.append((part, *found))
            return spans

    def _rendered_above(
        self, frame: ScreenBuffer, item: int, *, row: int, through: range, joins: Sequence[bool]
    ) -> str:
        """The text of `item` above its row `row`, then the painted cells of `through` when it starts inside that row."""
        above = self.transcript.rows(item, width=self.view.width)[:row]
        wraps = self.transcript.continued(item, width=self.view.width)
        decoder = TranscriptDecoder()
        preceding: list[str] = []
        for index, text in enumerate(above):
            code = self.transcript.code_row(item, index, width=self.view.width)
            line = decoder.decode_line(text) if code is None or code.line is None else code.line.text
            preceding.append(line.plain)
        flags = list(wraps[: len(above)])
        if through.stop > through.start:
            preceding.append(cells_text(frame, through, joins=joins, code=self._code_rows, whole=through))
            flags.append(wraps[len(above)] if len(above) < len(wraps) else False)
        return flow_rows(preceding, flags)

    def _selection_joins(self) -> tuple[bool, ...]:
        """Pinned rows never wrap on, and neither does a row the scroll hint covers."""
        return self._joins[: self._transcript_rows - self._hint_on_transcript]

    def _url_at(self, cell: tuple[int, int]) -> str | None:
        assert self._frame is not None
        if (link := link_at(self._links, cell)) is not None:
            return link
        url = url_at(self._frame, cell, rows=self._transcript_rows - self._hint_on_transcript, joins=self._joins)
        # A code line's edge can cut a URL, leaving an incomplete address.
        return None if url is not None and ELLIPSIS in url and cell[0] in self._code_rows else url

    def _paint_soon(self) -> None:
        """Paint once the event loop finishes the current callback, or now outside one.

        The input reader handles every pending report in one callback, and a trackpad sends wheel
        and drag reports in bursts. A frame costs milliseconds, so painting per report stalled input
        for a burst's worth of frames that were each replaced at once; this paints the last one.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.refresh()
            return
        if not self._paint_scheduled:
            self._paint_scheduled = True
            loop.call_soon(self._scheduled_paint)

    def _paint_later(self, delay: float) -> None:
        """Paint after `delay` seconds; outside the event loop, as from a worker thread, the editor's next tick does."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if not self._paint_delayed:
            self._paint_delayed = True
            loop.call_later(delay, self._delayed_paint)

    def _delayed_paint(self) -> None:
        self._paint_delayed = False
        self.refresh()

    def _scheduled_paint(self) -> None:
        self._paint_scheduled = False
        self.refresh()

    @property
    def page(self) -> int:
        """Rows one PageUp moves: the transcript's height, keeping a row of context."""
        _, height = self._geometry()
        return max(1, height - len(self._rows) - 1)

    def _geometry(self) -> tuple[int, int]:
        width, height = self.size()
        return max(1, width), max(2, height)

    def paint(self, rows: tuple[str, ...], *, select_pinned: bool = False) -> None:
        """Pin `rows` under the transcript and enable the editor's input modes.

        `select_pinned` lets a drag or multi-click highlight and copy the pinned rows too. The default excludes
        editor and status rows from selection.

        The editor also repaints on a timer to pick up status changes, so a frame identical to the
        last one is skipped rather than rebuilt and diffed cell by cell.
        """
        with self._lock:
            width, height = self._geometry()
            if select_pinned != self._select_pinned:
                self.selection.clear()
                self._dirty = True
            self._select_pinned = select_pinned
            pinned = tuple(truncate(row, width) for row in _fit(rows, height))
            unchanged = (
                pinned == self._rows
                and self._modes
                and not self._dirty
                and (self._previous is not None or self._inline_rows > 0)
                and self._painted_as == (width, height, theme.name())
            )
            self._rows = pinned
            self._live = True
            self.transcript.changed = self.changed
            if not unchanged:
                self._paint(modes=True)

    def _paint(self, *, modes: bool = False) -> None:
        with self.transcript.painting():
            self._paint_inner(modes=modes)

    def _paint_inner(self, *, modes: bool = False) -> None:
        width, height = self._geometry()
        moved = self._inline_moved(width=width, height=height)
        self.transcript.pan_code = self.full_screen or moved
        if not self.full_screen and not moved and self._paint_compact(modes=modes, width=width, height=height):
            return
        self.full_screen = self.transcript.pan_code = True
        parts: list[str] = []
        if not self._screen:
            if self._modes:
                # The inline panel pushed its modes on the main screen; Kitty keeps a flag stack per screen.
                parts.append(MODES_OFF)
                self._modes, modes = False, True
            if moved:
                # Only the cursor's row is surely still the panel's.
                self._inline_rows = 1
            parts.append(self._erase_inline() + ENTER)
            self._screen = True
            self._previous = None
        if modes and not self._modes:
            parts.append(MODES_ON)
            self._modes = True
        rows = _fit(self._rows, height)
        bottom = height - len(rows)
        frame = ScreenBuffer(width, height)
        self.view.draw(frame.region(Rect(0, 0, width, bottom)), False)
        links: list[PaintedLink] = []
        for index, row in enumerate(rows):
            paint_row(frame.region(Rect(0, bottom + index, width, 1)), y=0, row=row, links=links)
        # A URL the hint covers part of is not opened.
        self._hint_on_transcript = self.view.anchor is not None and _show_scrolled_hint(
            frame, top=bottom, keyboard=self.keyboard_labels()
        )
        self._joins, self._transcript_rows, self._code_rows = self.view.joins(), bottom, self.view.code_rows
        self.selection.highlight(
            frame,
            rows=height if self._select_pinned else bottom,
            joins=self._selection_joins(),
            previous=self._frame,
            code=self._code_rows,
        )
        parts.append(render_diff(self._previous, frame))
        self._previous = self._frame = frame
        self._links = links
        self._dirty = False
        self._painted_at = self.clock()
        self._painted_as = (width, height, theme.name())
        if text := ''.join(parts):
            self.output.write('\x1b[?2026h' + text + '\x1b[?2026l')
            self.output.flush()

    def _paint_compact(self, *, modes: bool, width: int, height: int) -> bool:
        """Paint the inline panel, or print a released one, unless it has to move to the alternate screen."""
        if not self._rows:
            return self._print_released(width=width, height=height)
        pinned = _fit(self._rows, height)
        if (shown := self._unprinted(width=width, limit=height - len(pinned))) is None:
            return False
        self._paint_inline([*shown, *pinned], modes=modes, width=width, height=height)
        return True

    def _inline_moved(self, *, width: int, height: int) -> bool:
        """Whether a resize may have moved the inline rows, so erasing them by count would guess.

        A narrower or wider terminal reflows them, and a shorter one can push some into scrollback.
        """
        painted = self._painted_as
        return self._inline_rows > 0 and painted is not None and (painted[0] != width or painted[1] > height)

    def _unprinted(self, *, width: int, limit: int) -> list[str] | None:
        """The transcript rows not yet in the terminal's scrollback, or `None` once there are `limit` of them."""
        shown: list[str] = []
        with self.transcript.painting():
            for item in self.transcript.unprinted():
                shown += self.transcript.rows(item, width=width)
                if len(shown) >= limit:
                    return None
        return shown

    def _paint_inline(self, lines: list[str], *, modes: bool, width: int, height: int) -> None:
        """Paint `lines` over the inline panel's rows on the main screen, scrolling earlier output up as it grows."""
        self.view.follow()  # Every unprinted row shows, so there is nothing to scroll back to.
        parts: list[str] = []
        if modes and not self._modes:
            parts.append(KEYS_ON)
            self._modes = True
        parts += [INLINE_ON, self._erase_inline() or '\r', '\r\n'.join(f'{line}\x1b[0m' for line in lines)]
        self.output.write('\x1b[?2026h' + ''.join(parts) + '\x1b[?2026l')
        self.output.flush()
        self._inline_rows = len(lines)
        self._dirty = False
        self._painted_at = self.clock()
        self._painted_as = (width, height, theme.name())

    def _print_released(self, *, width: int, height: int) -> bool:
        """Print the completed transcript into scrollback while nothing is pinned, and paint only an unfinished line.

        A command run meanwhile may write to the terminal itself, so no more rows stay than that line,
        which a later erase would count; a progress line such as a `!` command's dots still shows.
        """
        tail = self.transcript.rows(self.transcript.end, width=width) if self._partial else ()
        if len(tail) >= height:
            # A repaint cannot erase rows that scrolled off, and tmux saves a screen erased from its top row to history.
            return False
        parts = [erase + INLINE_OFF] if (erase := self._erase_inline()) else []
        if printed := self.transcript.printed(width=width):
            parts.append(printed.replace('\n', '\r\n') if self.output.isatty() else printed)
        if tail:
            parts.append('\x1b[?2026h' + INLINE_ON + '\r\n'.join(f'{row}\x1b[0m' for row in tail) + '\x1b[?2026l')
            self._inline_rows = len(tail)
        if parts:
            self.output.write(''.join(parts))
            self.output.flush()
        self._dirty = False
        self._painted_at = self.clock()
        self._painted_as = (width, height, theme.name())
        return True

    def _erase_inline(self) -> str:
        """Return to the inline panel's first row and clear it and everything below, the whole screen after `clear`, or nothing."""
        rows, self._inline_rows = self._inline_rows, 0
        if self._wipe:
            self._wipe = False
            return '\x1b[0m\x1b[H\x1b[2J'
        if not rows:
            return ''
        return '\x1b[0m\r' + (f'\x1b[{rows - 1}A' if rows > 1 else '') + '\x1b[J'

    def _leave(self) -> None:
        parts: list[str] = []
        if self._modes:
            parts.append(MODES_OFF)
            self._modes = False
        if self._screen:
            parts.append(LEAVE)
            self._screen = False
            self._previous = None
        elif erase := self._erase_inline():
            parts.append(erase + INLINE_OFF)
        if parts:
            self.output.write(''.join(parts))
            self.output.flush()

    def release(self, *, turn_running: bool = False) -> None:
        """Drop the editor rows and input modes before a menu, command, or shell takes over.

        The transcript stays on screen, and output the command prints still appears. An inline panel
        prints it into scrollback instead, keeping no rows: what takes over may write to the terminal
        itself, below rows the panel would later erase by count. While `turn_running`, the turn may
        still extend what it streamed, so an inline panel moves to the alternate screen instead.
        """
        with self._lock:
            if turn_running and not self.full_screen:
                self.full_screen = self._dirty = True
            if self._partial:
                self.transcript.write('\n')
                self._partial = False
            if self.selection.clear():
                self._dirty = True
            if self._modes:
                self.output.write(MODES_OFF)
                self.output.flush()
                self._modes = False
            if self._rows:
                self._rows = ()
                self._dirty = True
            self.refresh()

    def restore(self) -> None:
        """Leave the alternate screen or erase the inline panel, then print the session into the terminal's scrollback.

        Not `close`: `io.IOBase` calls that when the object is collected.
        """
        with self._lock:
            self._live = False
            self._leave()
            self.release()
            width, _ = self._geometry()
            if printed := self.transcript.printed(width=width):
                self.output.write(printed.replace('\n', '\r\n') if self.output.isatty() else printed)
                self.output.flush()


def _fit(rows: tuple[str, ...], height: int) -> tuple[str, ...]:
    """The last pinned rows that leave the transcript at least one row, keeping at least one."""
    return rows[-max(1, height - 2) :]


def _show_scrolled_hint(frame: ScreenBuffer, *, top: int, keyboard: KeyboardLabels) -> bool:
    """Paint the scroll hint at the right end of the editor's bottom rule; return whether it went on the transcript.

    That rule is the last pinned row made only of `─`, so the hint covers no text and stays put
    while the working title above the draft changes. Pinned rows without a rule, such as line input
    on the alternate screen, get it on the last transcript row.
    """
    rules = [y for y in range(top, frame.height) if frame.row_text(y) == '─' * frame.width]
    y = rules[-1] if rules else top - 1
    text = scrolled_hint(width=frame.width, keyboard=keyboard)
    if not text:
        return False
    hint = f'{theme.sgr(theme.MUTED)}\x1b[7m{text}\x1b[0m'
    frame.region(Rect(0, y, frame.width, 1)).ansi(max(0, frame.width - visible_length(text)), 0, hint)
    return y < top
