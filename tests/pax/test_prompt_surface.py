"""The live panel paints frames from the transcript, on the alternate screen, and prints the session on close."""

import asyncio
import gc
import io
import threading
import weakref
from collections.abc import Callable
from functools import partial
from typing import SupportsIndex

import pytest
from rich.console import Console
from rich.text import Text
from termflow.ansi import make_clipboard_copy
from termflow.live import Region, ScreenBuffer
from termflow.live.buffer import REVERSE
from termflow.themes import reset_palette

from pydantic_ai_pax.config.input_bindings import KeyboardLabels
from pydantic_ai_pax.ui.control_hints import ControlHints
from pydantic_ai_pax.ui.prompt import prompt_surface
from pydantic_ai_pax.ui.prompt.prompt_selection import REPEAT_INTERVAL, MouseReport, Selection, hyperlink, mouse_report
from pydantic_ai_pax.ui.prompt.prompt_surface import (
    ENTER,
    FRAME_INTERVAL,
    INLINE_OFF,
    KEYS_ON,
    LEAVE,
    MAX_HELD_OSC,
    MODES_OFF,
    MODES_ON,
    WHEEL_ROWS,
    PromptSurface,
    open_in_browser,
)
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock, TranscriptBuffer
from pydantic_ai_pax.ui.prompt.transcript_view import TranscriptView
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.terminal_osc import (
    RESTORE_TITLE,
    SAVE_TITLE,
    ProgressState,
    osc_notification,
    osc_progress,
    osc_title,
    scan_terminal_controls,
    tmux_passthrough,
)
from tests._regex_steps import GROWTH_LIMIT
from tests.pax.surface_terminal import SurfaceTerminal

ROWS = ('TOP', 'DRAFT', 'BOTTOM', 'FOOTER')
SCROLLED_HINT = ' ↓ more below · PgDn/Fn+↓ page down '


def test_terminal_fixture_returns_on_main_screen_newlines_only() -> None:
    terminal = SurfaceTerminal(width=4, height=3)
    terminal.write('abcdef\nxy')
    assert terminal.lines() == ['abcd', 'ef', 'xy']
    terminal.write('\x1b[?1049h\x1b[1;1Hab\ncd')
    assert terminal.lines() == ['ab', '  cd', '']


class Screen:
    def __init__(self, *, width: int = 80, height: int = 24, inline: bool = False) -> None:
        self.now = 0.0
        self.terminal = SurfaceTerminal(width=width, height=height)
        self.opened: list[str] = []
        self.surface = PromptSurface(
            output=self.terminal,
            size=lambda: (self.terminal.width, self.terminal.height),
            clock=lambda: self.now,
            open_url=self.opened.append,
        )
        self.surface.full_screen = not inline

    def write(self, text: str) -> None:
        """Write a frame interval apart, so every write paints."""
        self.now += FRAME_INTERVAL
        self.surface.write(text)

    def lines(self) -> list[str]:
        return self.terminal.lines()


def test_modified_key_and_mouse_reporting_are_scoped_to_editor_ownership() -> None:
    output = io.StringIO()
    surface = PromptSurface(output=output, size=lambda: (80, 24))
    surface.full_screen = True
    for activation in range(1, 3):
        surface.paint(ROWS)
        surface.paint((*ROWS, 'EXTRA ROW'))
        assert output.getvalue().count(MODES_ON) == activation
        assert output.getvalue().count(MODES_OFF) == activation - 1
        surface.release()
        surface.release()
        assert output.getvalue().count(MODES_OFF) == activation
    # Kitty keeps a flag stack per screen: push after entering, pop before leaving.
    assert output.getvalue().index(ENTER) < output.getvalue().index(MODES_ON)
    surface.restore()
    assert output.getvalue().rindex(MODES_OFF) < output.getvalue().rindex(LEAVE)
    assert output.getvalue().count(ENTER) == output.getvalue().count(LEAVE) == 1


def test_output_fills_the_panel_above_the_pinned_rows() -> None:
    screen = Screen()
    screen.write('before the editor\n')
    assert screen.terminal.getvalue() == '', 'nothing paints before the editor opens'
    screen.surface.paint(ROWS)
    assert screen.terminal.alternate
    for chunk in ('one', ' two', '\n', 'next'):
        screen.write(chunk)
    lines = screen.lines()
    assert lines[:3] == ['before the editor', 'one two', 'next']
    assert lines[-4:] == list(ROWS)
    assert not any(lines[3:-4])


def test_typing_sends_only_the_changed_cells_without_showing_the_cursor() -> None:
    screen = Screen()
    screen.write('transcript\n')
    screen.surface.paint(ROWS)
    start = len(screen.terminal.getvalue())
    screen.surface.paint(('TOP', 'DRAFT!', 'BOTTOM', 'FOOTER'))
    update = screen.terminal.getvalue()[start:]
    assert '!' in update and 'DRAFT' not in update and 'transcript' not in update and 'FOOTER' not in update
    assert '\x1b[?25h' not in update and '\x1b[2J' not in update
    start = len(screen.terminal.getvalue())
    screen.surface.paint(('TOP', 'DRAFT!', 'BOTTOM', 'FOOTER'))
    assert screen.terminal.getvalue()[start:] == ''


def test_an_unchanged_frame_is_not_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    screen = Screen()
    draws: list[Region] = []
    draw = screen.surface.view.draw

    def counted(region: Region, focused: bool) -> None:
        draws.append(region)
        draw(region, focused)

    monkeypatch.setattr(screen.surface.view, 'draw', counted)
    screen.surface.paint(ROWS)
    for _ in range(10):
        screen.surface.paint(ROWS)
    assert len(draws) == 1
    for change in (
        lambda: screen.surface.paint(('TOP', 'DRAFT!', 'BOTTOM', 'FOOTER')),
        lambda: screen.write('output\n'),
        lambda: screen.terminal.resize(width=60, height=24),
        screen.surface.resize_notice,
    ):
        change()
        screen.surface.paint(('TOP', 'DRAFT!', 'BOTTOM', 'FOOTER'))
        screen.surface.paint(('TOP', 'DRAFT!', 'BOTTOM', 'FOOTER'))
    assert len(draws) == 5
    assert screen.lines()[0] == 'output'


def test_editor_growth_takes_rows_from_the_transcript_and_gives_them_back() -> None:
    screen = Screen(height=8)
    screen.surface.paint(ROWS)
    for index in range(10):
        screen.write(f'line {index}\n')
    screen.surface.paint(('TOP', 'DRAFT', 'SECOND LINE', 'BOTTOM', 'FOOTER'))
    assert screen.lines() == ['line 8', 'line 9', '', 'TOP', 'DRAFT', 'SECOND LINE', 'BOTTOM', 'FOOTER']
    screen.surface.paint(ROWS)
    assert screen.lines() == ['line 7', 'line 8', 'line 9', '', *ROWS]


def test_writes_inside_a_frame_interval_wait_for_refresh() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('first\n')
    screen.surface.write('second\n')
    assert 'second' not in screen.lines()
    screen.surface.refresh()
    assert 'second' in screen.lines()
    start = len(screen.terminal.getvalue())
    screen.surface.refresh()
    assert screen.terminal.getvalue()[start:] == ''


async def test_writes_inside_a_frame_interval_paint_once_it_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    # A short interval stands in for a frame, so waiting it out costs a millisecond.
    monkeypatch.setattr(prompt_surface, 'FRAME_INTERVAL', 0.001)
    screen = Screen()
    screen.surface.paint(ROWS)
    frames = screen.terminal.getvalue().count('\x1b[?2026h')
    screen.surface.write('first\n')
    screen.surface.write('second\n')
    assert 'first' not in screen.lines(), 'within a frame of the last one'
    await asyncio.sleep(0.01)
    assert 'second' in screen.lines(), 'without waiting for the editor to repaint'
    assert screen.terminal.getvalue().count('\x1b[?2026h') == frames + 1, 'one frame shows both writes'


def test_resize_rewraps_the_transcript_from_the_retained_output() -> None:
    screen = Screen(width=40)
    screen.surface.paint(ROWS)
    screen.write('x' * 60 + '\n')
    assert screen.lines()[:2] == ['x' * 40, 'x' * 20]
    screen.terminal.resize(width=80, height=30)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    assert screen.lines()[0] == 'x' * 60
    assert screen.lines()[-4:] == list(ROWS)
    assert '\x1b[3J' not in screen.terminal.getvalue()


def test_resize_notice_repaints_every_cell() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    start = len(screen.terminal.getvalue())
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    assert '\x1b[2J' in screen.terminal.getvalue()[start:]


def test_menus_get_the_main_screen_and_held_output_shows_afterwards() -> None:
    screen = Screen()
    screen.write('conversation\n')
    screen.surface.paint(ROWS)
    screen.surface.release()
    with screen.surface.held(), screen.surface.held():
        assert not screen.terminal.alternate
        start = len(screen.terminal.getvalue())
        screen.write('streamed while the menu was open\n')
        screen.surface.refresh()
        assert screen.terminal.getvalue()[start:] == ''
    screen.surface.paint(ROWS)
    assert screen.terminal.alternate
    assert screen.lines()[:2] == ['conversation', 'streamed while the menu was open']


def test_inline_widgets_keep_the_panel_on_screen() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.surface.release()
    with screen.surface.held(leave_screen=False):
        screen.write('question\n')
        assert 'question' not in screen.lines()
        screen.surface.paint(('1. Patch',))
        assert screen.terminal.alternate
        assert screen.lines()[0] == 'question' and screen.lines()[-1] == '1. Patch'


def test_released_panel_bounds_repaints_for_a_growing_line() -> None:
    """Not a VCR test: painting an unfinished line is local, with no model request."""
    screen = Screen(width=40, height=8, inline=True)
    screen.surface.paint(ROWS)
    screen.surface.release()
    chunks = [f'{i:040d}' for i in range(64)]
    start = screen.terminal.tell()
    first_half = 0
    for i, chunk in enumerate(chunks, 1):
        screen.write(chunk)
        screen.surface.refresh()
        if i == 7:
            assert not screen.terminal.alternate
        if i == 8:
            assert screen.terminal.alternate, 'tmux would save a full screen to history when it is erased'
        if i == 32:
            first_half = screen.terminal.tell() - start
    assert screen.terminal.tell() - start < 3 * first_half
    screen.write('\n')
    screen.surface.restore()
    assert [*screen.terminal.history, *screen.lines()] == [*chunks, '']


def test_released_panel_shows_command_output_without_editor_rows() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('partial')
    screen.surface.release()
    assert screen.lines()[0] == 'partial'
    assert not any(row in screen.lines() for row in ROWS)
    screen.write('command output\n')
    assert screen.lines()[:2] == ['partial', 'command output']
    assert screen.terminal.alternate


async def test_close_prints_the_session_into_the_main_screen_once() -> None:
    screen = Screen()
    screen.terminal.write('$ clai2\r\n')
    transcript = screen.surface.transcript
    console = Console(file=screen.terminal, force_terminal=True)
    with transcript.capture(console):
        console.print('banner')
    screen.terminal.write('\r')  # Startup runs in cooked mode, where the newline also returned the carriage.
    screen.surface.paint(ROWS)
    screen.write('\x1b]8;;https://example.com\x1b\\linked\x1b]8;;\x1b\\ answer')
    await screen.surface.drain()
    screen.surface.restore()
    assert not screen.terminal.alternate
    assert screen.lines()[:3] == ['$ clai2', 'banner', 'linked answer']
    # The surface prints CRLF rows, and Rich 15.0.0's `from_ansi` blanks each one:
    # https://github.com/Textualize/rich/issues/4090
    printed = Text.from_ansi(screen.terminal.getvalue().rsplit(LEAVE, 1)[1].replace('\r\n', '\n'))
    assert printed.get_style_at_offset(Console(), 0).link == 'https://example.com', 'scrollback keeps links'
    screen.surface.restore()
    assert screen.lines()[:4] == ['$ clai2', 'banner', 'linked answer', '']


def test_close_leaves_lines_forgotten_by_clear_out_of_scrollback() -> None:
    output = io.StringIO()
    surface = PromptSurface(output=output, size=lambda: (80, 24))
    surface.write('before clear\n')
    surface.transcript.clear()
    surface.write('after clear\n')
    assert [Text.from_ansi(row).plain for row in surface.transcript.frame(width=80, height=5).rows] == [
        'after clear',
        '',
    ]
    surface.restore()
    assert output.getvalue() == 'after clear\n'


def test_clear_blanks_the_panel_and_follows_new_output() -> None:
    screen = Screen(height=10)
    screen.surface.paint(ROWS)
    for index in range(20):
        screen.write(f'line {index}\n')
    screen.write('partial')
    screen.surface.scroll(3)
    start = len(screen.terminal.getvalue())
    screen.surface.clear()
    screen.surface.paint(ROWS)
    assert '\x1b[2J' in screen.terminal.getvalue()[start:], 'every cell repaints'
    assert '\x1b[3J' not in screen.terminal.getvalue(), 'the terminal scrollback is left alone'
    assert screen.surface.view.anchor is None
    assert screen.lines() == [''] * 6 + list(ROWS)
    screen.write('after\n')
    screen.surface.refresh()
    assert screen.lines()[:2] == ['after', '']
    screen.surface.restore()
    assert not screen.terminal.alternate
    assert screen.lines()[0] == 'after', 'cleared output does not reach the scrollback on exit'


def test_clear_keeping_current_output_lets_a_running_turn_finish_its_line_or_part() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('earlier\n')
    screen.write('\x1b[1mbold ')
    screen.surface.clear(keep_current=True)
    screen.write('line\n')
    assert screen.lines()[:2] == ['bold line', '']

    def render(*, source: str, width: int) -> str:
        # The width and theme never change, so the streamed rows show and nothing renders again.
        raise NotImplementedError

    block = screen.surface.markdown(render=render, width=80)
    block.write('streamed ')
    screen.surface.clear(keep_current=True)
    block.write('answer\n')
    screen.surface.refresh()
    assert screen.lines()[:2] == ['streamed answer', '']

    screen.write('tool output\n')
    screen.surface.clear(keep_current=True)
    screen.surface.paint(ROWS)
    assert not any(screen.lines()[:-4]), 'a part followed by other output is finished'


@pytest.mark.parametrize('terminator', ['\x07', '\x1b\\'])
def test_palette_controls_reach_the_terminal_and_repaint(terminator: str) -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    start = len(screen.terminal.getvalue())
    screen.write(f'\x1b]11;#0a1929{terminator}')
    assert screen.terminal.getvalue()[start:] == f'\x1b]11;#0a1929{terminator}', 'the frame waits for the next refresh'
    screen.surface.refresh()
    assert '\x1b[2J' in screen.terminal.getvalue()[start:], 'every cell repaints in the new colours'
    assert screen.surface.transcript.frame(width=80, height=2).rows == ('',)


async def test_palette_reset_reaches_the_terminal_unsplit_on_a_slow_runner() -> None:
    """Termflow writes a reset as three controls; no frame may paint between them, however slow."""
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('partial')
    await screen.surface.drain()
    start = len(screen.terminal.getvalue())

    class Slow(io.StringIO):
        def write(self, text: str) -> int:
            screen.now += 1  # Every write lands after the frame interval.
            return screen.surface.write(text)

    reset_palette(output=Slow())
    update = screen.terminal.getvalue()[start:]
    assert update == '\x1b]104\x07\x1b]111\x07\x1b]110\x07'
    screen.surface.refresh()
    assert screen.terminal.getvalue()[start:].count('\x1b[2J') == 1, 'one repaint, not one per control'
    await screen.surface.drain()
    rows = [Text.from_ansi(row).plain for row in screen.surface.transcript.frame(width=80, height=5).rows]
    assert rows == ['partial', ''], 'controls are not content, so no blank line follows'


def test_scrolling_holds_the_view_while_output_arrives_and_returns_to_follow() -> None:
    screen = Screen(height=10)
    rule = '─' * 80
    screen.surface.paint((rule, 'DRAFT', rule, 'FOOTER'))
    for index in range(20):
        screen.write(f'line {index}\n')
    assert screen.lines()[:6] == [f'line {index}' for index in range(15, 20)] + ['']
    assert screen.surface.page == 5
    screen.surface.scroll(screen.surface.page)
    view = screen.lines()[:6]
    assert view == [f'line {index}' for index in range(10, 16)], 'the hint covers no transcript row'
    assert screen.lines()[6:9] == [
        rule,
        'DRAFT',
        rule[len(SCROLLED_HINT) :] + SCROLLED_HINT.rstrip(),
    ], 'it sits in the rule below the draft'
    screen.write('line 20\n')
    assert screen.lines()[:5] == view[:5]
    screen.surface.scroll(100)
    assert screen.lines()[0] == 'line 0', 'scrolling stops at the oldest row'
    screen.surface.scroll(-100)
    assert screen.surface.view.anchor is None
    assert screen.lines()[:6] == [f'line {index}' for index in range(16, 21)] + ['']


def test_scrolled_hint_without_an_editor_rule_marks_the_last_transcript_row() -> None:
    screen = Screen(height=10)
    screen.surface.paint(('Sign-in code:', 'ANSWER'))
    for index in range(20):
        screen.write(f'line {index}\n')
    screen.surface.scroll(screen.surface.page)
    assert screen.lines()[7].endswith(SCROLLED_HINT.rstrip())


def test_short_transcripts_do_not_scroll() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('only line\n')
    screen.surface.scroll(5)
    assert screen.surface.view.anchor is None
    assert screen.lines()[0] == 'only line'


def test_scroll_anchor_survives_eviction_by_following_again() -> None:
    terminal = SurfaceTerminal(width=40, height=8)
    surface = PromptSurface(
        output=terminal,
        size=lambda: (40, 8),
        transcript=TranscriptBuffer(max_lines=10),
        clock=lambda: 1.0,
    )
    surface.full_screen = True
    surface.paint(('EDITOR',))
    for index in range(10):
        surface.write(f'line {index}\n')
    surface.scroll(3)
    assert surface.view.anchor is not None
    for index in range(10, 30):
        surface.write(f'line {index}\n')
    surface.refresh()
    assert surface.view.anchor is None
    assert 'line 29' in terminal.lines()


def test_markdown_renders_again_for_a_new_width_or_theme() -> None:
    calls: list[tuple[int, str]] = []

    def render(*, source: str, width: int) -> str:
        calls.append((width, theme.name()))
        return f'{theme.name()} {width}: {source}\n'

    screen = Screen(width=40)
    screen.surface.paint(ROWS)
    block = screen.surface.markdown(render=render, width=40, streaming=True)
    block.extend('**bold**')
    block.write('streamed bold\n')
    screen.surface.refresh()
    assert screen.lines()[0] == 'streamed bold'
    block.end()
    assert calls == []
    screen.terminal.resize(width=60, height=24)
    screen.surface.paint(ROWS)
    assert screen.lines()[0] == 'default 60: **bold**'
    with theme.use(lambda: 'github_light'):
        screen.surface.paint(ROWS)
        assert screen.lines()[0] == 'github_light 60: **bold**'
        screen.surface.paint(ROWS)
    assert calls == [(60, 'default'), (60, 'github_light')]
    block.freeze()
    screen.surface.paint(ROWS)
    assert screen.lines()[0] == 'streamed bold', 'an aborted part keeps what it showed'


def test_a_part_streaming_across_a_resize_renders_again_only_when_it_ends() -> None:
    """Rendering the whole part again on every frame made each frame cost the whole part."""
    calls: list[int] = []

    def render(*, source: str, width: int) -> str:
        calls.append(width)
        return f'rendered at {width}: {source}\n'

    screen = Screen(width=40)
    screen.surface.paint(ROWS)
    block = screen.surface.markdown(render=render, width=40, streaming=True)
    block.extend('one')
    block.write('one ')
    screen.terminal.resize(width=10, height=24)
    for word in ('two', 'three', 'four'):
        block.extend(f' {word}')
        block.write(f'{word} ')
        screen.surface.paint(ROWS)
    assert screen.lines()[:2] == ['one two th', 'ree four'], 'the streamed rows wrap to the new width'
    assert calls == []
    block.end()
    screen.surface.paint(ROWS)
    assert screen.lines()[:3] == ['rendered a', 't 10: one', 'two three']
    screen.surface.paint(ROWS)
    assert calls == [10]


def test_a_theme_change_repaints_earlier_tool_output_in_the_new_palette() -> None:
    def truecolor(colour: str) -> str:
        red, green, blue = (int(colour[index : index + 2], 16) for index in (1, 3, 5))
        return f'38;2;{red};{green};{blue}m'

    selected = ['default']
    screen = Screen(width=40)
    with theme.use(lambda: selected[0]):
        screen.write(f'\x1b[{truecolor(theme.color(theme.MUTED))}earlier tool output\x1b[0m\n')
        screen.surface.paint(ROWS)
        painted = len(screen.terminal.getvalue())
        selected[0] = 'tokyo_night'
        screen.surface.paint(ROWS)
    assert truecolor('#84889D') in screen.terminal.getvalue()[painted:], "tokyo_night's slot 8, raised to 4.5:1"
    assert screen.lines()[0] == 'earlier tool output'


async def test_drain_settles_a_partial_line_once() -> None:
    surface = PromptSurface(output=io.StringIO(), size=lambda: (80, 24))
    surface.write('partial')
    await surface.drain()
    await surface.drain()
    assert [Text.from_ansi(row).plain for row in surface.transcript.frame(width=80, height=5).rows] == ['partial', '']
    assert surface.isatty() is False


async def test_a_burst_of_wheel_reports_paints_once_after_the_input_callback() -> None:
    screen = Screen(height=10)
    screen.surface.paint(ROWS)
    for index in range(40):
        screen.write(f'line {index}\n')
    newest = int(screen.lines()[0].split()[1])
    frames = screen.terminal.getvalue().count('\x1b[?2026h')
    for _ in range(5):
        screen.surface.transcript_key('mouse', '\x1b[<64;1;1M')
    assert screen.terminal.getvalue().count('\x1b[?2026h') == frames, 'nothing paints mid-burst'
    await asyncio.sleep(0)
    assert screen.terminal.getvalue().count('\x1b[?2026h') == frames + 1, 'one frame shows the whole burst'
    assert screen.lines()[0] == f'line {newest - 5 * WHEEL_ROWS}'
    await asyncio.sleep(0)
    assert screen.terminal.getvalue().count('\x1b[?2026h') == frames + 1


def test_scroll_before_open_and_during_a_hold_does_not_paint() -> None:
    screen = Screen()
    screen.surface.scroll(1)
    assert screen.terminal.getvalue() == ''
    screen.surface.paint(ROWS)
    with screen.surface.held():
        start = len(screen.terminal.getvalue())
        screen.surface.scroll(1)
        assert screen.terminal.getvalue()[start:] == ''


def test_a_surface_replaced_by_a_reload_is_not_kept_by_its_markdown_parts() -> None:
    transcript = TranscriptBuffer()
    old = PromptSurface(output=io.StringIO(), size=lambda: (40, 10), transcript=transcript)

    def render(*, source: str, width: int) -> str:
        return source

    part = old.markdown(render=render, width=40)
    part.extend('kept')
    part.write('kept\n')
    # Blocks from before the fix held the surface's callback.
    vars(part)['_changed'] = old.changed
    PromptSurface(output=io.StringIO(), size=lambda: (40, 10), transcript=transcript).paint(ROWS)
    TranscriptBuffer.rebind(transcript)
    released = weakref.ref(old)
    del old
    gc.collect()
    assert released() is None
    assert transcript.frame(width=20, height=10).rows[0] == 'kept'


def test_a_surface_that_never_paints_leaves_markdown_repaints_with_the_painted_one() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    PromptSurface(output=io.StringIO(), size=lambda: (80, 24), transcript=screen.surface.transcript)

    def render(*, source: str, width: int) -> str:
        raise NotImplementedError

    block = screen.surface.markdown(render=render, width=80)
    screen.now += FRAME_INTERVAL
    block.write('streamed\n')
    assert screen.lines()[0] == 'streamed', 'a reload that failed before painting keeps the old surface repainting'


def test_transcript_scrolls_rows_within_one_wrapped_item_and_skips_empty_parts() -> None:
    from pydantic_ai_pax.ui.prompt.transcript_view import TranscriptView

    buffer = TranscriptBuffer()
    view = TranscriptView(buffer)
    assert view.window(width=4, height=0) == []

    # Empty Markdown parts have no rows, but still have an id. They were streamed at another
    # width, so each window renders them again, and they stay empty.
    def render(*, source: str, width: int) -> str:
        assert (source, width) == ('', 4)
        return ''

    buffer.markdown(render=render, width=1)
    buffer.write('abcdefghijklmnopqrstuvwxyz\n')
    buffer.markdown(render=render, width=1)
    assert view.window(width=4, height=3) == ['uvwx', 'yz', '']
    view.scroll(3)
    assert view.window(width=4, height=3) == ['ijkl', 'mnop', 'qrst']
    view.scroll(-1)
    assert view.window(width=4, height=3) == ['mnop', 'qrst', 'uvwx']
    view.anchor = (2, 0)  # A part that is still empty.
    assert view.window(width=4, height=3) == ['qrst', 'uvwx', 'yz']
    view.scroll(-100)
    assert view.anchor is None
    # An empty anchor at the very beginning falls back to the last row.
    view.anchor = (0, 0)
    assert view.window(width=4, height=3) == ['uvwx', 'yz', '']


@pytest.mark.parametrize('terminator', ['\x07', '\x1b\\'])
def test_palette_controls_split_across_writes_reach_the_terminal_whole(terminator: str) -> None:
    control = f'\x1b]11;#0a1929{terminator}'
    for split in range(1, len(control)):
        screen = Screen()
        screen.surface.paint(ROWS)
        start = len(screen.terminal.getvalue())
        screen.write('text ' + control[:split])
        screen.write(control[split:] + 'more\n')
        assert screen.terminal.getvalue()[start:].count(control) == 1, split
        assert [Text.from_ansi(row).plain for row in screen.surface.transcript.frame(width=80, height=5).rows] == [
            'text more',
            '',
        ]


def test_controls_only_split_does_not_mark_a_partial_line() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('\x1b]104')
    screen.write('\x07')
    assert '\x1b]104\x07' in screen.terminal.getvalue()
    assert not screen.surface._partial  # pyright: ignore[reportPrivateUsage]


def test_overlong_unterminated_control_is_dropped_not_held_forever() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('\x1b]11;' + 'x' * (MAX_HELD_OSC + 1))
    screen.write('\x07after\n')
    assert '\x1b]11;' not in screen.terminal.getvalue()
    assert screen.surface._held == ''  # pyright: ignore[reportPrivateUsage]


def test_split_hyperlinks_stay_in_the_transcript_and_are_not_forwarded() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('\x1b]8;;https://example.com')
    screen.write('\x1b\\link\x1b]8;;\x1b\\\n')
    assert '\x1b]8;;https://example.com' not in screen.terminal.getvalue()
    assert Text.from_ansi(screen.surface.transcript.frame(width=80, height=5).rows[0]).plain == 'link'


def test_tmux_passthrough_and_title_stack_controls_forward_without_entering_transcript() -> None:
    screen = Screen()
    screen.surface.paint(ROWS)
    start = len(screen.terminal.getvalue())
    passthrough = '\x1bPtmux;\x1b\x1b]9;Task finished.\x07\x1b\\'
    title_stack = '\x1b[22;0t\x1b]0;Auth refactor\x07\x1b[23;0t'
    screen.write(passthrough + title_stack)
    forwarded = screen.terminal.getvalue()[start:]
    assert passthrough in forwarded
    assert title_stack in forwarded
    assert not screen.surface._partial  # pyright: ignore[reportPrivateUsage]
    assert screen.surface.transcript.frame(width=80, height=5).rows == ('',)


def test_tmux_passthrough_split_across_writes_forwards_whole() -> None:
    passthrough = '\x1bPtmux;\x1b\x1b]9;4;3\x07\x1b\\'
    for split in range(1, len(passthrough)):
        screen = Screen()
        screen.surface.paint(ROWS)
        start = len(screen.terminal.getvalue())
        screen.write('before ' + passthrough[:split])
        screen.write(passthrough[split:] + 'after\n')
        assert screen.terminal.getvalue()[start:].count(passthrough) == 1, split
        assert [Text.from_ansi(row).plain for row in screen.surface.transcript.frame(width=80, height=5).rows] == [
            'before after',
            '',
        ]


@pytest.mark.parametrize('control', ['\x1b[22;0t', '\x1b[23;0t'])
def test_title_stack_csi_split_across_writes_forwards_whole(control: str) -> None:
    for split in range(1, len(control)):
        screen = Screen()
        screen.surface.paint(ROWS)
        start = len(screen.terminal.getvalue())
        screen.write('before ' + control[:split])
        screen.write(control[split:] + 'after\n')
        assert screen.terminal.getvalue()[start:].count(control) == 1, split
        assert [Text.from_ansi(row).plain for row in screen.surface.transcript.frame(width=80, height=5).rows] == [
            'before after',
            '',
        ]


class _TrackedStr(str):
    """String subclass that counts characters touched by `find`, `startswith`, and indexing/slicing."""

    chars: int

    def __new__(cls, value: str) -> '_TrackedStr':
        obj = super().__new__(cls, value)
        obj.chars = 0
        return obj

    def find(self, sub: str, start: SupportsIndex | None = None, end: SupportsIndex | None = None, /) -> int:
        s = 0 if start is None else int(start)
        e = len(self) if end is None else min(int(end), len(self))
        idx = super().find(sub, s, e)
        self.chars += (e - s) if idx == -1 else (idx - s + len(sub))
        return idx

    def startswith(
        self, prefix: str | tuple[str, ...], start: SupportsIndex | None = None, end: SupportsIndex | None = None, /
    ) -> bool:
        self.chars += len(prefix) if isinstance(prefix, str) else max(len(p) for p in prefix)
        return super().startswith(prefix, start, end)

    def __getitem__(self, key: SupportsIndex | slice) -> str:
        res = super().__getitem__(key)
        self.chars += len(res)
        return res


def test_terminal_control_scanning_is_linear_and_handles_malformed_escapes(monkeypatch: pytest.MonkeyPatch) -> None:
    # Repeated ESC pairs, tmux prefixes, ordinary CSIs, non-tmux DCS, and ST-terminated OSC 8 scan linearly.
    cases: tuple[tuple[Callable[[int], str], bool], ...] = (
        (lambda n: '\x1bPtmux;' + '\x1b\x1b' * n, True),
        (lambda n: '\x1bPtmux;\x1b' * n, True),
        (lambda n: '\x1b[31m' * n, False),
        (lambda n: '\x1bP+q1234567' * n, False),
        (lambda n: '\x1b]8;;https://example.com\x1b\\x\x1b]8;;\x1b\\' * n, False),
    )
    for build, expect_tail in cases:
        steps: list[int] = []
        for n in (8, 16, 32):
            raw = build(n)
            tracked = _TrackedStr(raw)
            expected: tuple[list[str], str, str] = ([], '', raw) if expect_tail else ([], raw, '')
            assert scan_terminal_controls(tracked) == expected
            steps.append(tracked.chars)
        assert 0 < steps[1] - steps[0]
        assert steps[2] - steps[1] <= GROWTH_LIMIT * (steps[1] - steps[0])
    # Repeated split writes of an unterminated OSC remain bounded by `MAX_HELD_OSC`.
    monkeypatch.setattr(prompt_surface, 'MAX_HELD_OSC', 16)
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write('\x1b]11;')
    for _ in range(3):
        screen.write('a' * 6)
        assert len(screen.surface._held) <= 16  # pyright: ignore[reportPrivateUsage]
    assert screen.surface._held == ''  # pyright: ignore[reportPrivateUsage]
    # Malformed or non-terminal escapes stay in content and do not swallow valid controls that follow.
    assert scan_terminal_controls('\x1b]11;bad\x1b]11;ok\x07') == (['\x1b]11;ok\x07'], '\x1b]11;bad', '')
    assert scan_terminal_controls('\x1bPtmux;bad\x1b]9;ok\x07') == (['\x1b]9;ok\x07'], '\x1bPtmux;bad', '')
    assert scan_terminal_controls('\x1bP+q\x1b7plain') == ([], '\x1bP+q\x1b7plain', '')
    assert scan_terminal_controls('\x1bP+q') == ([], '\x1bP+q', '')


def press(column: int, row: int) -> str:
    return f'\x1b[<0;{column};{row}M'


def drag(column: int, row: int) -> str:
    return f'\x1b[<32;{column};{row}M'


def release(column: int, row: int) -> str:
    return f'\x1b[<0;{column};{row}m'


def highlighted(surface: PromptSurface) -> list[str]:
    """The text of each painted row's reverse-video cells."""
    frame = surface._frame  # pyright: ignore[reportPrivateUsage]
    assert frame is not None
    rows: list[str] = []
    for row in range(frame.height):
        cells = range(row * frame.width, (row + 1) * frame.width)
        text = ''.join(frame.chars[index] for index in cells if frame.attrs[index] & REVERSE)
        if text and SCROLLED_HINT.strip() not in text:  # The hint is reverse video of its own.
            rows.append(text)
    return rows


def test_dragging_highlights_cells_and_releasing_copies_them() -> None:
    """The panel reports the mouse for the wheel, so most terminals no longer select text themselves."""
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('first line here\nsecond line\nthird\n')
    assert screen.surface.transcript_key('mouse', press(7, 1)) is None
    assert highlighted(screen.surface) == [], 'a press alone selects nothing'
    assert screen.surface.transcript_key('mouse', drag(10, 1)) is None
    assert highlighted(screen.surface) == ['line']
    assert screen.surface.transcript_key('mouse', drag(3, 3)) is None
    assert highlighted(screen.surface) == ['line here' + ' ' * 25, 'second line' + ' ' * 29, 'thi']
    start = len(screen.terminal.getvalue())
    assert screen.surface.transcript_key('mouse', release(3, 3)) == 'line here\nsecond line\nthi'
    assert screen.terminal.getvalue()[start:] == make_clipboard_copy('line here\nsecond line\nthi')
    assert highlighted(screen.surface), 'the copied cells stay highlighted'
    assert screen.lines()[:3] == ['first line here', 'second line', 'third'], 'selection never changes text'


def test_a_drag_across_a_soft_wrap_copies_one_line() -> None:
    """A row the panel wrapped onto is the same line, so the copy has no newline there; real line breaks stay."""
    screen = Screen(width=20, height=12)
    screen.surface.paint(ROWS)
    line = 'one two three four five six seven'
    edge = 'aaaa bbbb cccc dddd eeee'  # Wraps right after a space, which the copy keeps.
    screen.write(f'{line}\n{edge}\nnext\n')
    assert screen.lines()[:5] == [line[:20], line[20:], edge[:19], edge[20:], 'next']
    for report in (press(1, 1), drag(3, 5)):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(3, 5)) == f'{line}\n{edge}\nnex'


def test_double_clicking_a_word_selects_and_copies_it() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('alpha beta gamma\n')
    for report in (press(9, 1), release(9, 1), press(9, 1)):
        assert screen.surface.transcript_key('mouse', report) is None
    assert highlighted(screen.surface) == ['beta']
    assert screen.surface.transcript_key('mouse', release(9, 1)) == 'beta'


def test_triple_clicking_selects_and_copies_the_whole_wrapped_line() -> None:
    screen = Screen(width=20, height=12)
    screen.surface.paint(ROWS)
    line = 'one two three four five six seven'
    screen.write(f'{line}\nnext\n')
    assert screen.lines()[:3] == [line[:20], line[20:], 'next']
    for report in (press(3, 2), release(3, 2), press(3, 2), release(3, 2), press(3, 2)):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(3, 2)) == line


def clicks(screen: Screen, column: int, row: int, count: int) -> str | None:
    """What `count` quick clicks at one cell copied."""
    copied = None
    for _ in range(count):
        assert screen.surface.transcript_key('mouse', press(column, row)) is None
        copied = screen.surface.transcript_key('mouse', release(column, row))
    return copied


def test_a_double_clicked_word_stops_at_blanks_and_ghostty_boundaries() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('call(foo, "a.b/c") $HOME\n日本語 text\n')
    assert clicks(screen, 7, 1, 2) == 'foo'
    assert clicks(screen, 13, 1, 2) == 'a.b/c', 'dots and slashes stay in the word'
    assert clicks(screen, 22, 1, 2) == 'HOME'
    assert clicks(screen, 5, 1, 2) == '(', 'a boundary selects only itself'
    assert clicks(screen, 4, 2, 2) == '日本語', 'the right half of a double-width character'
    assert clicks(screen, 30, 1, 2) is None, 'a blank has nothing to copy'
    assert highlighted(screen.surface) == [' ']


def test_a_double_clicked_word_continues_across_a_soft_wrap() -> None:
    screen = Screen(width=20, height=12)
    screen.surface.paint(ROWS)
    screen.write('one two three four five six seven\nfive\n')
    assert clicks(screen, 20, 1, 2) == 'five'
    assert clicks(screen, 2, 2, 2) == 'five'
    assert clicks(screen, 4, 3, 2) == 'five', 'a line of its own'


def test_repeat_clicks_count_only_on_one_cell_within_the_interval() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('alpha beta gamma\n')
    assert clicks(screen, 9, 1, 1) is None
    screen.now += REPEAT_INTERVAL / 2
    assert clicks(screen, 9, 1, 1) == 'beta', 'within the interval'
    screen.now += 1
    assert clicks(screen, 9, 1, 1) is None, 'too late: a single click again'
    assert highlighted(screen.surface) == []
    assert clicks(screen, 10, 1, 1) is None, 'another cell starts over'
    assert clicks(screen, 10, 1, 2) == 'alpha beta gamma', 'the third click selects the line'
    assert clicks(screen, 10, 1, 1) is None, 'a fourth click starts over'
    assert highlighted(screen.surface) == []


def test_a_press_after_a_drag_starts_a_new_selection() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('alpha beta\n')
    for report in (press(1, 1), drag(3, 1)):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(3, 1)) == 'alp'
    assert clicks(screen, 1, 1, 1) is None
    assert highlighted(screen.surface) == []
    for report in (press(1, 1), drag(1, 1)):  # Motion that stays on the pressed cell is no drag.
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(1, 1)) == 'alpha'


def test_double_clicking_a_url_opens_it_once_then_selects_the_word() -> None:
    """A click opens the URL as it does on its own; the second click selects instead of opening it again."""
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('See https://ai.pydantic.dev/docs, then\n')
    assert clicks(screen, 15, 1, 2) == '//ai.pydantic.dev/docs', 'Ghostty ends a word at `:`'
    assert screen.opened == ['https://ai.pydantic.dev/docs']


def test_dragging_after_a_double_or_triple_click_extends_by_words_or_lines() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('alpha beta gamma delta\nsecond line\nthird\n')
    clicks(screen, 14, 1, 1)
    for report in (press(14, 1), drag(9, 1)):
        screen.surface.transcript_key('mouse', report)
    assert highlighted(screen.surface) == ['beta gamma']
    screen.surface.transcript_key('mouse', drag(20, 1))
    assert screen.surface.transcript_key('mouse', release(20, 1)) == 'gamma delta'
    clicks(screen, 3, 2, 2)
    for report in (press(3, 2), drag(2, 3)):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(2, 3)) == 'second line\nthird'


def test_a_triple_clicked_line_ends_at_the_hint_and_the_pinned_rows() -> None:
    """Rows the hint covers, and rows pinned under the transcript, are never part of a transcript line."""
    long = 'x' * 50
    screen = Screen(width=20, height=10)
    screen.surface.paint(ROWS)
    screen.write(''.join(f'line {index}\n' for index in range(4)) + f'{long}\nend\n')
    screen.surface.scroll(2)
    assert screen.lines()[3:6] == [long[:20], long[20:40], long[40:47] + ' ↓ PgDn/Fn+↓']
    assert clicks(screen, 3, 4, 3) == long[:40]
    screen = Screen(width=20, height=10)
    screen.surface.paint(('TOP', '─' * 20, 'DRAFT'), select_pinned=True)
    screen.write(''.join(f'line {index}\n' for index in range(5)) + f'{long}\nend\n')
    screen.surface.scroll(3)
    assert screen.lines()[5:8] == [long[:20], long[20:40], 'TOP'], 'the line goes on below the transcript'
    assert clicks(screen, 2, 8, 3) == 'TOP'


def test_multi_clicks_on_an_unselectable_row_select_nothing() -> None:
    """A press on the editor or status rows ends at the last transcript cell, which must not grow to its word or line."""
    screen = Screen(width=10, height=8)
    screen.surface.paint(ROWS)
    screen.write(''.join(f'row {index}\n' for index in range(9)) + 'last words')
    assert screen.lines()[3:6] == ['last words', 'TOP', 'DRAFT']
    start = len(screen.terminal.getvalue())
    for count in (2, 3):
        screen.now += 1
        assert clicks(screen, 3, 6, count) is None, count
        assert highlighted(screen.surface) == [], count
    assert '\x1b]52;' not in screen.terminal.getvalue()[start:]
    screen.now += 1
    assert clicks(screen, 3, 4, 2) == 'last', 'the transcript row itself still selects'


def test_a_drag_on_unselectable_rows_selects_nothing() -> None:
    """A drag that starts and ends below the transcript must not clamp onto its last cell.

    Not a VCR test: mouse selection over locally painted cells makes no provider request.
    """
    screen = Screen(width=10, height=8)
    screen.surface.paint(ROWS)
    screen.write(''.join(f'row {index}\n' for index in range(9)) + 'last words')
    assert screen.lines()[3:6] == ['last words', 'TOP', 'DRAFT']
    for report in (press(1, 5), drag(3, 6)):
        screen.surface.transcript_key('mouse', report)
    assert highlighted(screen.surface) == []
    assert screen.surface.transcript_key('mouse', release(3, 6)) is None
    assert Selection(anchor=(0, 0), head=(0, 1)).span(ScreenBuffer(4, 1), rows=0, joins=()) == range(0)


def test_a_soft_wrap_before_a_double_width_character_copies_no_padding() -> None:
    """A double-width character that does not fit wraps to the next row, leaving the last cell blank."""
    screen = Screen(width=5, height=8)
    screen.surface.paint(('ED',))
    screen.write('ab日本語\n')
    frame = screen.surface._frame  # pyright: ignore[reportPrivateUsage]
    assert frame is not None
    assert frame.chars[:10] == ['a', 'b', '日', '', ' ', '本', '', '語', '', ' ']
    for report in (press(1, 1), drag(4, 2)):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(4, 2)) == 'ab日本語'
    assert clicks(screen, 3, 1, 2) == 'ab日本語', 'a double-click steps over the padding'
    assert clicks(screen, 1, 2, 2) == 'ab日本語'


def test_a_drag_from_the_right_half_of_a_double_width_character_keeps_it() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('日本語 text\n')
    for report in (press(4, 1), drag(6, 1)):
        screen.surface.transcript_key('mouse', report)
    assert highlighted(screen.surface) == ['本語']
    assert screen.surface.transcript_key('mouse', release(6, 1)) == '本語'


def test_a_wrapped_line_copies_without_its_trailing_blanks() -> None:
    screen = Screen(width=5, height=8)
    screen.surface.paint(('ED',))
    screen.write('abc' + ' ' * 10 + '\nnext\n')
    for report in (press(1, 1), drag(2, 4)):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(2, 4)) == 'abc\nne'


def test_a_copy_joins_the_rows_its_frame_painted() -> None:
    """Output that changes the rows before the next paint must not change where the copy breaks lines."""
    screen = Screen(width=20, height=8)
    screen.surface.paint(('ED',))
    screen.write('y' * 50)  # Unfinished, so a carriage return rewrites it.
    for report in (press(1, 1), drag(5, 2)):
        screen.surface.transcript_key('mouse', report)
    screen.surface.write('\rshort')  # Inside the frame interval: the frame still shows the wrapped rows.
    assert screen.surface.transcript_key('mouse', release(5, 2)) == 'y' * 25


def test_a_paint_reads_each_items_wrap_flags_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A selection needs the frame's wrap flags, so every paint reads them; an unfinished line wraps again per read."""
    read: list[int] = []
    continued = TranscriptBuffer.continued

    def counting(transcript: TranscriptBuffer, item: int, *, width: int) -> tuple[bool, ...]:
        read.append(item)
        return continued(transcript, item, width=width)

    monkeypatch.setattr(TranscriptBuffer, 'continued', counting)
    screen = Screen(width=20, height=10)
    screen.surface.paint(ROWS)
    screen.write('y' * 50)
    assert screen.lines()[:3] == ['y' * 20, 'y' * 20, 'y' * 10]
    read.clear()
    screen.write('y')
    assert read == [screen.surface.transcript.end]


def test_question_selection_opt_in_does_not_leak_into_editor_rows() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS, select_pinned=True)
    for report in (press(1, 8), drag(5, 8)):
        screen.surface.transcript_key('mouse', report)
    assert highlighted(screen.surface) == ['DRAFT']
    screen.surface.paint(ROWS)
    assert highlighted(screen.surface) == []
    assert screen.surface.transcript_key('mouse', release(5, 8)) is None
    for row in (8, 10):
        for report in (press(1, row), drag(5, row), release(5, row)):
            assert screen.surface.transcript_key('mouse', report) is None
        assert not any(text.strip() for text in highlighted(screen.surface))


def test_dragging_backwards_selects_the_same_cells_in_reading_order() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('alpha beta\ngamma\n')
    for report in (press(3, 2), drag(1, 1), drag(7, 1), release(7, 1)):
        copied = screen.surface.transcript_key('mouse', report)
    assert copied == 'beta\ngam'


def test_clicks_other_buttons_and_blank_drags_copy_nothing() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('text\n')
    start = len(screen.terminal.getvalue())
    # A click, a drag that ends on its own cell, a release without a press, a right drag, junk.
    for report in (
        press(2, 1),
        release(2, 1),
        release(2, 1),
        '\x1b[<2;2;1M',
        '\x1b[<34;4;1M',
        '\x1b[<2;4;1m',
        'not a mouse report',
    ):
        assert screen.surface.transcript_key('mouse', report) is None
    assert highlighted(screen.surface) == []
    for report in (press(20, 3), drag(30, 4)):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', release(30, 4)) is None, 'blank cells have nothing to copy'
    assert '\x1b]52;' not in screen.terminal.getvalue()[start:]


def click(screen: Screen, column: int, row: int) -> list[str]:
    """The URLs one press and release at a cell opened."""
    opened = len(screen.opened)
    for report in (press(column, row), release(column, row)):
        assert screen.surface.transcript_key('mouse', report) is None
    return screen.opened[opened:]


def test_clicking_a_url_opens_it() -> None:
    """Reporting the mouse stops the terminal opening links on Cmd+click, and Cmd is never reported."""
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('See https://ai.pydantic.dev/docs, then\n(https://x.dev/Foo_(bar)).\n')
    assert click(screen, 5, 1) == ['https://ai.pydantic.dev/docs'], 'the first character'
    assert click(screen, 32, 1) == ['https://ai.pydantic.dev/docs'], 'the last character'
    assert click(screen, 33, 1) == [], 'trailing punctuation is not part of the URL'
    assert click(screen, 1, 1) == []
    assert click(screen, 10, 2) == ['https://x.dev/Foo_(bar)']
    assert click(screen, 2, 7) == [], 'the editor rows below the transcript'
    for report in (press(5, 1), drag(12, 1), release(12, 1)):
        screen.surface.transcript_key('mouse', report)
    assert len(screen.opened) == 3, 'a drag over a URL selects it instead'


def test_clicking_a_pinned_hyperlink_opens_its_target_and_a_transcript_one_does_not() -> None:
    """Painted cells drop OSC 8 hyperlinks, so the frame keeps which cells the shell's own rows link.

    A transcript label, as a model's `[label](url)`, hides where it goes, so it does not open on a click.
    """
    screen = Screen(width=60, height=10)
    # `沙箱` takes four cells, so the link starts at column 13, not 11.
    footer = f'fake 沙箱 | {hyperlink("watch live ↗", url="https://desktop.example/vnc.html")} | ' + hyperlink(
        'notes', url='mailto:ada@example.com'
    )
    screen.surface.paint(('TOP', 'DRAFT', 'BOTTOM', footer))
    row = Text('read ')
    row.append('continue', style='link https://example.com/?q=secret')
    Console(file=screen.surface, force_terminal=True, color_system='truecolor', width=60).print(row)
    screen.now += FRAME_INTERVAL
    screen.surface.refresh()
    assert screen.lines()[0] == 'read continue'
    assert screen.lines()[-1] == 'fake 沙箱 | watch live ↗ | notes'
    assert click(screen, 6, 1) == [], 'a transcript label'
    assert click(screen, 12, 10) == []
    assert click(screen, 13, 10) == ['https://desktop.example/vnc.html'], 'the first cell'
    assert click(screen, 24, 10) == ['https://desktop.example/vnc.html'], 'the arrow'
    assert click(screen, 25, 10) == []
    assert click(screen, 28, 10) == [], 'other schemes open only through the terminal'


def test_clicking_a_url_wrapped_across_rows_opens_all_of_it() -> None:
    url = 'https://github.com/pydantic/pydantic-ai/pull/9936/files'
    screen = Screen(width=20, height=12)
    screen.surface.paint(ROWS)
    screen.write(f'Go {url}\nnext\n')
    assert screen.lines()[:4] == [f'Go {url[:17]}', url[17:37], url[37:], 'next']
    assert click(screen, 10, 2) == [url]
    assert click(screen, 2, 3) == [url]
    assert click(screen, 2, 4) == []


def test_clicking_a_url_wrapped_before_a_double_width_character_opens_all_of_it() -> None:
    """Not a VCR test: a click over locally painted cells makes no provider request."""
    url = 'https://ex.com/日本語'
    screen = Screen(width=16, height=10)
    screen.surface.paint(ROWS)
    screen.write(f'{url}\nnext\n')
    assert screen.lines()[:3] == ['https://ex.com/', '日本語', 'next']
    assert click(screen, 3, 1) == [url]
    assert click(screen, 1, 2) == [url]
    assert click(screen, 6, 2) == [url], 'the right half of the last character'
    assert click(screen, 7, 2) == []
    assert click(screen, 16, 1) == [], 'the blank left by the wrap'


@pytest.mark.parametrize('after', ['next', 'API_KEY=secret'])
def test_a_url_ending_at_the_edge_never_runs_into_the_next_line(after: str) -> None:
    """Only genuine wraps join rows, so a click cannot open, or leak, the line after a URL."""
    url = 'https://example.com/a'
    screen = Screen(width=len(url), height=10)
    screen.surface.paint(ROWS)
    screen.write(f'{url}\n{after}\n')
    assert screen.lines()[:2] == [url, after]
    assert click(screen, 5, 1) == [url]
    assert click(screen, 2, 2) == []


@pytest.mark.parametrize(('keyboard', 'label'), [('mac', 'Fn+↓'), ('pc', 'PgDn'), ('neutral', 'PgDn/Fn+↓')])
def test_page_down_hint_moves_one_page_without_jumping_to_latest(keyboard: KeyboardLabels, label: str) -> None:
    screen = Screen(width=80, height=24)
    screen.surface.keyboard_labels = lambda: keyboard
    screen.surface.paint(ROWS)
    screen.write(''.join(f'line {index}\n' for index in range(100)))
    screen.surface.transcript_key('pageup')
    screen.surface.transcript_key('pageup')
    screen.surface.refresh()
    assert any(f'{label} page down' in line for line in screen.lines())
    before = [Text.from_ansi(row).plain for row in screen.surface.view.window(width=80, height=5)]
    down = ControlHints(context='transcript', keyboard=keyboard).hint('page-down')
    screen.surface.transcript_key(down.keys[0])
    after = [Text.from_ansi(row).plain for row in screen.surface.view.window(width=80, height=5)]
    assert after[-1] == f'line {int(before[-1].removeprefix("line ")) + screen.surface.page}'
    assert screen.surface.view.anchor is not None
    screen.surface.transcript_key(down.keys[0])
    assert screen.surface.view.anchor is None


def test_tiny_transcript_keeps_its_last_row_when_no_indicator_fits() -> None:
    screen = Screen(width=2, height=6)
    screen.surface.paint(('D',))
    screen.write('a\nb\nc\nd\ne\nf\ng\n')
    screen.surface.scroll(1)
    assert screen.surface.view.anchor is not None
    assert screen.lines() == ['c', 'd', 'e', 'f', 'g', 'D']


def test_a_url_cut_off_by_the_viewport_is_not_opened() -> None:
    """Its address is incomplete, and its visible part may even be another URL from its query."""
    outer, inner = 'https://a.dev/?next=', 'https://b.dev/page'
    screen = Screen(width=20, height=8)
    screen.surface.paint(ROWS)
    screen.write(f'{outer}{inner}\ndone\nmore\n')
    assert screen.lines()[:4] == [inner, 'done', 'more', ''], 'the first row scrolled away above'
    assert click(screen, 3, 1) == []
    screen.surface.transcript_key('pageup')
    assert screen.lines()[:2] == [outer, inner], 'once all of it shows'
    assert click(screen, 3, 2) == [outer + inner]
    url = 'https://github.com/pydantic/pydantic-ai/pull/9936/files'
    screen = Screen(width=20, height=8)
    screen.surface.paint(ROWS)
    screen.write(''.join(f'line {index}\n' for index in range(4)) + f'{url}\n')
    screen.surface.scroll(2)
    assert screen.lines()[2:4] == [url[:20], url[20:27] + ' ↓ PgDn/Fn+↓'], (
        'with no editor rule, the hint covers the URL'
    )
    assert click(screen, 3, 3) == []


def test_a_url_wrapped_inside_markdown_opens_whole() -> None:
    url = 'https://github.com/pydantic/pydantic-ai/pull/9936/files'

    def render(*, source: str, width: int) -> str:
        return f'{source}\nafter\n'

    screen = Screen(width=20, height=12)
    screen.surface.paint(ROWS)
    block = screen.surface.markdown(render=render, width=40)
    block.extend(url)
    screen.surface.paint(ROWS)
    assert screen.lines()[:4] == [url[:20], url[20:40], url[40:], 'after']
    assert click(screen, 3, 2) == [url]
    assert click(screen, 2, 4) == []


def test_a_click_before_the_next_paint_reads_rows_that_have_since_shrunk() -> None:
    """A part that ends between a paint and a click may have fewer rows than the frame shows."""

    def render(*, source: str, width: int) -> str:
        return 'https://x.dev\n'

    screen = Screen(width=20, height=12)
    screen.surface.paint(ROWS)
    block = screen.surface.markdown(render=render, width=40, streaming=True)
    block.extend('one')
    block.write('a\nb\nc\nhttps://x.dev\n')
    screen.terminal.resize(width=30, height=12)
    screen.surface.paint(ROWS)
    assert screen.surface.transcript_key('mouse', press(3, 4)) is None
    # It ends inside the frame interval, so it paints after the release.
    block.end()
    assert screen.surface.transcript_key('mouse', release(3, 4)) is None
    assert screen.opened == ['https://x.dev'], 'the click opens the URL the frame still shows'


def test_a_click_before_the_next_paint_uses_the_wraps_of_the_painted_rows() -> None:
    """A part that ends between a paint and a click may wrap its rows differently than the frame shows."""
    url = 'https://a.dev/xxxxxx'

    def render(*, source: str, width: int) -> str:
        return f'{url}evil.dev/steal\n'

    screen = Screen(width=len(url), height=12)
    screen.surface.paint(ROWS)
    block = screen.surface.markdown(render=render, width=40, streaming=True)
    block.extend('source')
    screen.now += FRAME_INTERVAL
    block.write(f'{url}\nevil.dev/steal\n')
    assert screen.lines()[:2] == [url, 'evil.dev/steal']
    assert screen.surface.transcript_key('mouse', press(3, 1)) is None
    block.end()
    assert screen.surface.transcript_key('mouse', release(3, 1)) is None
    assert screen.opened == [url]


def test_opening_a_url_does_not_wait_for_the_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.prompt_surface.open_browser', opened.append)
    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.prompt_surface.Thread', _Inline)
    open_in_browser('https://ai.pydantic.dev')
    assert opened == ['https://ai.pydantic.dev']


class _Inline:
    def __init__(self, *, target: Callable[[str], object], args: tuple[str], daemon: bool) -> None:
        assert daemon, 'a browser that never returns must not keep Pax alive'
        self.target, self.args = target, args

    def start(self) -> None:
        self.target(*self.args)


def test_scrolling_resizing_and_releasing_the_panel_clear_the_highlight() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    for index in range(20):
        screen.write(f'line {index}\n')

    def select() -> None:
        for report in (press(1, 1), drag(4, 1), release(4, 1)):
            screen.surface.transcript_key('mouse', report)
        assert highlighted(screen.surface) == ['line']

    select()
    screen.surface.transcript_key('mouse', '\x1b[<64;1;1M')
    assert screen.surface.view.anchor is not None, 'the wheel still scrolls'
    assert highlighted(screen.surface) == [], 'the selected text moved away'
    select()
    screen.surface.transcript_key('pagedown')
    assert screen.surface.view.anchor is None and highlighted(screen.surface) == []
    select()
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    assert highlighted(screen.surface) == []
    select()
    screen.surface.clear()  # Ctrl+L.
    assert screen.surface.selection.anchor is None
    for index in range(20):
        screen.write(f'line {index}\n')
    select()
    screen.surface.release()
    assert highlighted(screen.surface) == [], 'a menu or command never shows a stale highlight'
    screen.surface.release()


def test_output_that_moves_the_selected_text_drops_the_selection() -> None:
    """Screen cells, not transcript rows: a release must never copy text the user did not drag over."""
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    for index in range(4):
        screen.write(f'line {index}\n')
    for report in (press(1, 1), drag(6, 1)):
        screen.surface.transcript_key('mouse', report)
    assert highlighted(screen.surface) == ['line 0']
    screen.write('line 4\n')  # Below the selection: the selected cells still show the same text.
    assert highlighted(screen.surface) == ['line 0']
    screen.write('line 5\nline 6\n')  # Following the newest output scrolls `line 0` away.
    assert screen.lines()[0] != 'line 0'
    assert highlighted(screen.surface) == []
    assert screen.surface.transcript_key('mouse', drag(6, 1)) is None, 'the drag ended with the selection'
    assert screen.surface.transcript_key('mouse', release(6, 1)) is None
    assert '\x1b]52;' not in screen.terminal.getvalue()


def test_a_drag_during_a_hold_highlights_on_the_next_frame() -> None:
    """An inline question repaints the panel itself after each report."""
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('context\n')
    screen.surface.release()
    with screen.surface.held(leave_screen=False):
        screen.surface.paint(('1. Patch',))
        for report in (press(1, 1), drag(3, 1)):
            screen.surface.transcript_key('mouse', report)
        assert highlighted(screen.surface) == []
        screen.surface.paint(('1. Patch',))
        assert highlighted(screen.surface) == ['con']
        assert screen.surface.transcript_key('mouse', release(3, 1)) == 'con'


def test_a_release_before_any_frame_copies_nothing() -> None:
    surface = PromptSurface(output=io.StringIO(), size=lambda: (40, 10))
    surface.selection = Selection(anchor=(0, 0), head=(0, 3), held=True)
    assert surface.transcript_key('mouse', release(4, 1)) is None


def test_cells_already_in_reverse_video_still_look_selected() -> None:
    frame = ScreenBuffer(4, 1)
    frame.attrs[1] = REVERSE  # The editor's painted cursor, for example.
    Selection(anchor=(0, 0), head=(0, 2)).highlight(frame, rows=1, joins=(), previous=None)
    assert [attrs & REVERSE for attrs in frame.attrs] == [REVERSE, REVERSE, REVERSE, 0]


def test_releasing_another_button_mid_drag_does_not_end_it() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('alpha beta\n')
    for report in (press(1, 1), drag(3, 1), '\x1b[<2;3;1M'):
        screen.surface.transcript_key('mouse', report)
    assert screen.surface.transcript_key('mouse', '\x1b[<2;3;1m') is None, 'the right button let go'
    assert screen.surface.transcript_key('mouse', drag(5, 1)) is None
    assert screen.surface.transcript_key('mouse', release(5, 1)) == 'alpha'


def test_malformed_mouse_reports_are_ignored() -> None:
    assert mouse_report('\x1b[<' + '9' * 5000 + ';1;1M') is None, 'longer than `int` accepts'
    assert mouse_report('\x1b[<0;1M') is None
    assert mouse_report('\x1b[<0;10;5M') == MouseReport(button=0, cell=(4, 9), released=False)


def test_selection_spans_clamp_to_the_frame() -> None:
    selection = Selection(anchor=(-1, -5), head=(99, 99))
    frame = ScreenBuffer(4, 3)
    assert selection.span(frame, rows=3, joins=()) == range(0, 12)
    assert selection.span(frame, rows=2, joins=()) == range(0, 8), 'rows below the transcript are not selectable'
    assert Selection(anchor=(0, 0)).span(frame, rows=3, joins=()) == range(0)
    assert Selection(anchor=(0, 0)).text(frame, rows=3, joins=()) == '', 'a click selects nothing'


def test_a_drag_into_the_editor_copies_only_the_transcript() -> None:
    screen = Screen(width=40, height=10)
    screen.surface.paint(ROWS)
    screen.write('answer\n')
    for report in (press(1, 1), drag(5, 9)):  # Row 9 is the editor's `BOTTOM` row.
        screen.surface.transcript_key('mouse', report)
    assert not any(row in highlighted(screen.surface) for row in ROWS)
    assert screen.surface.transcript_key('mouse', release(5, 9)) == 'answer'


def test_the_wheel_scrolls_both_ways_with_or_without_modifiers() -> None:
    screen = Screen(height=10)
    screen.surface.paint(ROWS)
    for index in range(20):
        screen.write(f'line {index}\n')
    newest = screen.lines()[0]
    screen.surface.transcript_key('mouse', '\x1b[<68;1;1M')  # Shift+wheel up.
    assert screen.lines()[0] == f'line {int(newest.split()[1]) - WHEEL_ROWS}'
    screen.surface.transcript_key('mouse', '\x1b[<65;1;1M')
    assert screen.surface.view.anchor is None


def test_the_panel_starts_compact_below_earlier_output_and_grows_to_full_screen() -> None:
    """Like Claude Code: a short session leaves the shell above it, and only a full panel takes the screen."""
    terminal = SurfaceTerminal(width=40, height=10)
    ticks = iter(range(1000))
    surface = PromptSurface(output=terminal, size=lambda: (40, 10), clock=lambda: float(next(ticks)))
    terminal.write('$ clai2\r\n')
    console = Console(file=terminal, force_terminal=True)
    with surface.transcript.capture(console):
        console.print('banner')
    terminal.write('\r')  # Startup runs in cooked mode, where the newline also returned the carriage.
    surface.paint(ROWS)
    assert not terminal.alternate, 'the panel starts on the main screen'
    assert terminal.lines() == ['$ clai2', 'banner', '', *ROWS, '', '', '']
    surface.write('answer\n')
    assert terminal.lines() == ['$ clai2', 'banner', 'answer', '', *ROWS, '', '']
    surface.paint(('TOP', 'DRAFT', 'BOTTOM'))
    assert terminal.lines() == ['$ clai2', 'banner', 'answer', '', 'TOP', 'DRAFT', 'BOTTOM', '', '', '']
    surface.paint(ROWS)
    start = len(terminal.getvalue())
    surface.paint(ROWS)
    assert terminal.getvalue()[start:] == '', 'an unchanged panel is not painted again'
    with surface.held():
        assert terminal.lines() == ['$ clai2', 'banner', *[''] * 8], 'a full-screen menu finds the panel erased'
    surface.paint(ROWS)
    assert terminal.lines() == ['$ clai2', 'banner', 'answer', '', *ROWS, '', '']
    for index in range(3):
        surface.write(f'line {index}\n')
    assert not terminal.alternate
    assert terminal.lines() == ['banner', 'answer', 'line 0', 'line 1', 'line 2', '', *ROWS], 'it grows into scrollback'
    assert terminal.history == ['$ clai2']
    surface.write('line 3\n')
    assert terminal.alternate, 'output that fills the terminal takes it over'
    assert terminal.lines() == ['answer', *(f'line {index}' for index in range(4)), '', *ROWS]
    surface.restore()
    assert not terminal.alternate
    assert terminal.history == ['$ clai2']
    assert terminal.lines()[:7] == ['banner', 'answer', *(f'line {index}' for index in range(4)), '']


def test_a_width_change_moves_the_inline_panel_to_full_screen() -> None:
    """A terminal that reflows text moves the inline rows, so erasing them by count would guess."""
    screen = Screen(width=40, height=10, inline=True)
    screen.surface.paint(ROWS)
    assert not screen.terminal.alternate
    screen.terminal.resize(width=30, height=10)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    assert screen.terminal.alternate
    assert screen.lines()[-4:] == list(ROWS)
    screen.terminal.resize(width=40, height=12)
    screen.surface.paint(ROWS)
    assert screen.terminal.alternate, 'full screen is for good'


def test_a_taller_terminal_keeps_the_panel_inline_and_a_shorter_one_moves_it_to_full_screen() -> None:
    screen = Screen(width=40, height=10, inline=True)
    screen.surface.paint(ROWS)
    screen.terminal.resize(width=40, height=12)
    screen.surface.paint(ROWS)
    assert not screen.terminal.alternate
    assert screen.lines()[:5] == ['', *ROWS]
    # A shorter terminal may have pushed the panel's top rows into scrollback, out of reach of an erase.
    screen.terminal.resize(width=40, height=11)
    screen.surface.paint(ROWS)
    assert screen.terminal.alternate
    assert screen.lines()[-4:] == list(ROWS)


def test_releasing_the_inline_panel_prints_it_so_others_can_write_below() -> None:
    """A command such as `/update now` may write to the terminal itself, below rows the panel erases by count."""
    screen = Screen(width=40, height=10, inline=True)
    screen.terminal.write('$ clai2\r\n')
    screen.surface.paint(ROWS)
    screen.write('answer\n')
    screen.surface.release()
    assert not screen.terminal.alternate
    assert screen.lines()[:3] == ['$ clai2', 'answer', ''], 'the transcript is in scrollback; the editor is gone'
    screen.write('command output\n')
    screen.write('progress.')
    screen.write('.')
    screen.surface.refresh()  # The frame interval's float sum can fall just short.
    assert screen.lines()[2:5] == ['command output', 'progress..', ''], 'an unfinished line shows as it grows'
    screen.write(' done\n')
    screen.surface.refresh()
    assert screen.lines()[2:5] == ['command output', 'progress.. done', '']
    screen.terminal.write('written by the command itself\r\n')
    screen.surface.paint(ROWS)
    assert not screen.terminal.alternate, 'the panel comes back inline below it'
    printed = ['$ clai2', 'answer', 'command output', 'progress.. done', 'written by the command itself']
    assert screen.lines() == [*printed, '', *ROWS]
    screen.surface.restore()
    assert screen.lines()[:6] == [*printed, '']


def test_releasing_the_inline_panel_mid_turn_moves_it_to_full_screen() -> None:
    """The turn may still extend a part it streamed, so it cannot be printed into scrollback yet."""
    screen = Screen(width=40, height=10, inline=True)
    screen.surface.paint(ROWS)
    screen.write('streamed\n')
    screen.surface.release(turn_running=True)
    assert screen.terminal.alternate
    assert screen.lines()[0] == 'streamed'


def test_releasing_an_inline_widget_under_its_hold_erases_its_rows_once_the_hold_ends() -> None:
    """`ask_user` releases the panel inside the hold that kept it on screen."""
    screen = Screen(width=40, height=10, inline=True)
    screen.surface.paint(ROWS)
    screen.surface.release()
    with screen.surface.held(leave_screen=False):
        screen.surface.paint(('Question?', '> answer'))
        screen.surface.release()
    assert not any(row in screen.lines() for row in ('Question?', '> answer'))
    assert screen.terminal.getvalue().endswith(INLINE_OFF), 'the cursor shows and lines wrap again'


@pytest.mark.parametrize('inline', [True, False])
def test_a_two_row_terminal_keeps_the_last_pinned_row(inline: bool) -> None:
    screen = Screen(width=40, height=2, inline=inline)
    screen.surface.paint(ROWS)
    assert 'FOOTER' in screen.lines()
    assert KEYS_ON in screen.terminal.getvalue()
    start = len(screen.terminal.getvalue())
    screen.surface.paint(ROWS)
    assert screen.terminal.getvalue()[start:] == '', 'an unchanged panel is not painted again'


def test_a_shorter_terminal_moves_the_inline_panel_without_erasing_earlier_output() -> None:
    """Rows pushed off the top are not where a count would erase from."""
    screen = Screen(width=40, height=10, inline=True)
    screen.terminal.write(''.join(f'shell {index}\r\n' for index in range(5)))
    screen.surface.paint(ROWS)
    assert screen.lines()[:5] == [f'shell {index}' for index in range(5)]
    screen.terminal.resize(width=40, height=8)
    screen.surface.paint(ROWS)
    assert screen.terminal.main is not None
    assert [''.join(row).rstrip() for row in screen.terminal.main[0]][:5] == [f'shell {index}' for index in range(5)]


def test_clearing_the_inline_panel_clears_earlier_output_on_screen() -> None:
    """Ctrl+L and `/clear` leave a clean screen, as on the alternate one."""
    screen = Screen(width=40, height=10, inline=True)
    screen.terminal.write('$ clai2\r\n')
    screen.surface.paint(ROWS)
    screen.write('answer\n')
    screen.surface.clear()
    screen.surface.paint(ROWS)
    assert not screen.terminal.alternate
    assert screen.lines() == ['', *ROWS, *[''] * 5]
    screen.write('after\n')
    assert screen.lines()[:3] == ['after', '', 'TOP']


def test_an_empty_transcript_view_has_one_unjoined_row_boundary() -> None:
    assert TranscriptView(TranscriptBuffer()).joins() == (False,)


def _never_rendered(*, source: str, width: int) -> str:
    raise NotImplementedError


@pytest.mark.parametrize(
    'change',
    [
        partial(MarkdownBlock.extend, markdown='more'),
        partial(MarkdownBlock.write, text='more\n'),
        MarkdownBlock.end,
        MarkdownBlock.freeze,
        MarkdownBlock.abort,
        MarkdownBlock.invalidate,
        MarkdownBlock.clear,
    ],
)
@pytest.mark.parametrize('reloaded', [False, True])
def test_markdown_changes_hold_the_lock_that_paints_take(
    change: Callable[[MarkdownBlock], object], reloaded: bool
) -> None:
    """Line input and menus paint from a worker thread while a turn changes its parts on the event loop.

    Not a VCR test: this is an in-process lock invariant, with no provider request to record.
    """
    surface = PromptSurface(output=io.StringIO(), size=lambda: (80, 24))
    block = surface.markdown(render=_never_rendered, width=80, streaming=True)
    block.write('streamed\n')
    if reloaded:
        # A block retained from before the reload has no lock of its own.
        del block.lock
        TranscriptBuffer.rebind(surface.transcript)
    lock = surface._lock  # pyright: ignore[reportPrivateUsage]
    free: list[bool] = []

    def changed() -> None:
        thread = threading.Thread(target=lambda: free.append(lock.acquire(blocking=False)))
        thread.start()
        thread.join()

    surface.transcript.changed = changed
    change(block)
    assert free and not any(free), 'a paint on another thread could run mid-change'


@pytest.mark.parametrize(
    'control',
    [
        osc_title('Auth refactor'),
        '\x1b]1;icon\x07',
        '\x1b]2;window\x07',
        SAVE_TITLE,
        RESTORE_TITLE,
        osc_progress(ProgressState.INDETERMINATE, env={}),
        osc_progress(ProgressState.INDETERMINATE, env={'TMUX': '1'}),
        osc_notification('Task finished.', env={'TMUX': '1'}),
    ],
)
def test_title_and_progress_controls_do_not_force_a_full_repaint(control: str) -> None:
    """Not a VCR test: control parsing and repaint state are local, with no model request."""
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write(control)
    assert screen.surface._previous is not None  # pyright: ignore[reportPrivateUsage]
    screen.write('\x1b]11;#000000\x07')
    assert screen.surface._previous is None  # pyright: ignore[reportPrivateUsage]


def test_a_tmux_wrapped_palette_change_forces_a_full_repaint() -> None:
    """Not a VCR test: palette-control parsing is local, with no model request."""
    screen = Screen()
    screen.surface.paint(ROWS)
    screen.write(tmux_passthrough('\x1b]11;#000000\x07'))
    assert screen.surface._previous is None  # pyright: ignore[reportPrivateUsage]
