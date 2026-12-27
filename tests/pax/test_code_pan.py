"""Fenced code wider than the panel pans under a scrollbar on the alternate screen, and is whole everywhere else.

Not VCR tests: the input is mouse reports and Markdown, and the output is painted cells.
"""

from functools import partial

import pytest
from rich.console import Console
from rich.text import Text
from termflow.ansi.utils import visible_length
from wcwidth import iter_graphemes

from pydantic_ai import PartDeltaEvent, PartEndEvent, PartStartEvent, TextPart, TextPartDelta
from pydantic_ai_pax.ui.prompt.code_pan import CODE, CodeText
from pydantic_ai_pax.ui.prompt.prompt_surface import ARROW_COLUMNS, WHEEL_COLUMNS, PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock, TranscriptBuffer, encode
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer, render_markdown
from tests.pax.test_prompt_surface import ROWS, Screen, clicks, drag, highlighted, press, release

LONG = 'alpha bravo charlie delta echo foxtrot golf hotel'
"""49 cells, so a 20-cell panel leaves 29 to pan."""
FENCED = f'```\n{LONG}\nshort\n```'
WHEEL_LEFT, WHEEL_RIGHT, SHIFT_WHEEL_UP, SHIFT_WHEEL_DOWN = 66, 67, 68, 69


def show(surface: PromptSurface, source: str) -> MarkdownBlock:
    """A finished answer, as the stream renderer leaves it."""
    render = partial(render_markdown, thinking=False, colors='truecolor', mark_code=True)
    width, _ = surface.size()
    block = surface.markdown(render=render, width=width)
    block.write(render(source=source, width=width))
    block.extend(source)
    block.part = TextPart(source)
    block.end()
    return block


def screen_with(source: str, *, width: int = 20, height: int = 16) -> Screen:
    screen = Screen(width=width, height=height)
    screen.surface.paint(ROWS)
    show(screen.surface, source)
    screen.surface.refresh()
    return screen


def send(screen: Screen, *reports: str) -> str | None:
    """What the last of `reports` copied."""
    copied = None
    for report in reports:
        copied = screen.surface.transcript_key('mouse', report)
    return copied


def wheel(button: int, *, row: int, column: int = 5) -> str:
    return f'\x1b[<{button};{column};{row}M'


def test_a_long_line_is_clipped_over_a_scrollbar_and_the_wheel_pans_it() -> None:
    screen = screen_with(FENCED)
    assert screen.lines()[:5] == [
        'text ' + '─' * 15,
        'alpha bravo charlie…',
        'short',
        '← ━━━━━━────────── →',
        '─' * 20,
    ]
    send(screen, wheel(WHEEL_RIGHT, row=2))
    assert screen.lines()[1:4] == ['… bravo charlie del…', '…', '← ─━━━━━━───────── →']
    send(screen, wheel(SHIFT_WHEEL_DOWN, row=4))
    assert screen.lines()[1:3] == ['…vo charlie delta e…', '…'], 'Shift and the vertical wheel pan over the bar too'
    send(screen, wheel(WHEEL_LEFT, row=3), wheel(SHIFT_WHEEL_UP, row=3))
    assert screen.lines()[1] == 'alpha bravo charlie…'
    send(screen, *[wheel(WHEEL_RIGHT, row=2)] * 20)
    assert screen.lines()[1:4] == ['…' + LONG[-19:], '…', '← ──────────━━━━━━ →']


def test_only_overflowing_code_pans() -> None:
    screen = screen_with('one\n\n```\nfits\n```\n\n' + '\n\n'.join('abcdefgh'), height=10)
    before = screen.lines()
    send(screen, wheel(WHEEL_RIGHT, row=2), wheel(WHEEL_LEFT, row=9))
    assert screen.lines() == before, 'a sideways wheel does nothing elsewhere'
    assert not any('→' in line for line in before)
    send(screen, wheel(SHIFT_WHEEL_UP, row=1))
    assert screen.lines() != before, 'Shift with the wheel still scrolls the transcript there'


def test_the_vertical_wheel_over_long_code_scrolls_the_transcript() -> None:
    screen = screen_with('\n\n'.join('abcdefgh') + f'\n\n{FENCED}', height=12)
    row = next(index for index, line in enumerate(screen.lines(), 1) if '→' in line)
    before = screen.lines()
    send(screen, wheel(64, row=row))
    assert screen.lines()[3] == before[0]


def test_the_row_under_the_scroll_hint_does_not_pan() -> None:
    screen = screen_with('```\n' + f'{LONG}\n' * 20 + '```', height=12)
    send(screen, wheel(64, row=2))
    before = screen.lines()
    assert before[6] == 'alpha bravo charlie…' != before[7], 'the hint covers the last transcript row'
    send(screen, wheel(WHEEL_RIGHT, row=8))
    assert screen.lines() == before
    send(screen, wheel(WHEEL_RIGHT, row=7))
    assert screen.lines()[6] == '… bravo charlie del…'


def test_the_arrows_step_and_the_thumb_drags_without_selecting() -> None:
    screen = screen_with(FENCED)
    send(screen, press(20, 4), release(20, 4))
    assert screen.lines()[1] == '…' + LONG[ARROW_COLUMNS + 1 :][:18] + '…'
    send(screen, press(1, 4), release(1, 4))
    assert screen.lines()[1] == 'alpha bravo charlie…'

    # Grab the thumb by its second cell, and leave the bar's row while dragging.
    send(screen, press(4, 4), drag(9, 2))
    assert screen.lines()[3] == '← ─────━━━━━━───── →', 'the thumb stays under the pointer'
    send(screen, drag(80, 9))
    assert screen.lines()[3] == '← ──────────━━━━━━ →'
    assert send(screen, release(80, 9)) is None
    assert highlighted(screen.surface) == []
    send(screen, drag(3, 4))
    assert screen.lines()[3] == '← ──────────━━━━━━ →', 'the button is up'


def test_a_click_on_the_track_jumps_there_and_holds_the_thumb() -> None:
    screen = screen_with(FENCED)
    send(screen, press(13, 4))
    assert screen.lines()[3] == '← ───────━━━━━━─── →', 'centred on the pointer'
    send(screen, drag(12, 4))
    assert screen.lines()[3] == '← ──────━━━━━━──── →'
    # The release was lost, as when it came outside the window; a new press starts over.
    send(screen, press(3, 4))
    assert screen.lines()[3] == '← ━━━━━━────────── →'
    send(screen, press(2, 2), drag(4, 2))
    assert highlighted(screen.surface) == ['lph']


def test_panning_drops_the_selection() -> None:
    screen = screen_with(FENCED)
    send(screen, press(1, 2), drag(5, 2), release(5, 2))
    assert highlighted(screen.surface) == ['alpha']
    send(screen, wheel(WHEEL_RIGHT, row=2))
    assert highlighted(screen.surface) == []


def test_copies_hold_the_whole_line_and_no_chrome() -> None:
    screen = screen_with(f'```\n{LONG}\n  {LONG}\n```\nafter')
    send(screen, *[wheel(WHEEL_RIGHT, row=2)] * 2)
    assert clicks(screen, 5, 2, 3) == LONG
    screen.now += 1
    assert clicks(screen, 5, 3, 3) == f'  {LONG}'.rstrip()
    screen.now += 1
    row = screen.lines().index('after') + 1
    assert send(screen, press(4, 2), drag(5, row), release(5, row)) == (
        f'{LONG[2 * WHEEL_COLUMNS + 3 :]}\n  {LONG}\n{"─" * 20}\n\nafter'
    )
    assert not any('━' in text for text in highlighted(screen.surface)), 'the scrollbar is not highlighted'
    screen.now += 1
    assert send(screen, press(4, 2), drag(8, 2), release(8, 2)) == LONG[11:16], 'part of a line copies that part'


def test_a_double_click_copies_the_rest_of_a_word_the_edge_cuts() -> None:
    screen = screen_with(FENCED)
    send(screen, wheel(WHEEL_RIGHT, row=2), wheel(WHEEL_RIGHT, row=2))
    assert screen.lines()[1] == '…vo charlie delta e…'
    assert clicks(screen, 2, 2, 2) == 'bravo'
    screen.now += 1
    assert clicks(screen, 19, 2, 2) == 'echo'
    screen.now += 1
    assert clicks(screen, 6, 2, 2) == 'charlie'


def test_each_block_keeps_its_own_offset_across_resizes() -> None:
    screen = screen_with(f'{FENCED}\n\n{FENCED}', height=20)
    send(screen, *[wheel(WHEEL_RIGHT, row=9)] * 20)
    assert screen.lines()[1] == 'alpha bravo charlie…'
    assert screen.lines()[7].endswith('golf hotel')

    screen.terminal.resize(width=40, height=20)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    lines = screen.lines()
    assert lines[1] == LONG[:39] + '…'
    assert lines[7] == '…' + LONG[-39:], 'clamped to what the wider panel leaves to pan'

    screen.terminal.resize(width=60, height=20)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    assert screen.lines()[1:4] == [LONG, 'short', '─' * 60], 'no scrollbar once the block fits'


def test_a_panel_too_narrow_for_a_scrollbar_wraps() -> None:
    screen = screen_with('```\nalpha bravo\n```', width=7)
    assert screen.lines()[1:3] == ['alpha', 'bravo']


def test_inline_code_wraps_until_the_panel_fills_the_terminal() -> None:
    screen = Screen(width=20, height=16, inline=True)
    screen.surface.paint(ROWS)
    show(screen.surface, FENCED)
    screen.surface.refresh()
    assert not screen.terminal.alternate
    assert screen.lines()[1:5] == ['alpha bravo charlie', 'delta echo foxtrot', 'golf hotel', 'short']
    assert not any(cue in line for line in screen.lines() for cue in '…→')
    screen.write('\n' * 12)
    assert screen.terminal.alternate
    screen.surface.scroll(100)
    assert 'alpha bravo charlie…' in screen.lines()


def test_the_scrollback_gets_whole_lines() -> None:
    screen = screen_with(FENCED, width=60)
    screen.terminal.resize(width=20, height=16)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    send(screen, wheel(WHEEL_RIGHT, row=2))
    start = len(screen.terminal.getvalue())
    screen.surface.restore()
    printed = Text.from_ansi(screen.terminal.getvalue()[start:].replace('\r', '')).plain
    assert LONG in printed
    assert not any(cue in printed for cue in '…→━')


async def test_a_streaming_block_pans_as_it_grows_and_keeps_its_offset_once_lexed() -> None:
    screen = Screen(width=20, height=16)
    screen.surface.paint(ROWS)
    console = Console(file=screen.surface, force_terminal=True, color_system='truecolor', width=20)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth_seconds=0)
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('')))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(f'```\n{LONG}\n')))
    assert renderer._writer is not None  # pyright: ignore[reportPrivateUsage]
    renderer._writer.commit('')  # pyright: ignore[reportPrivateUsage]
    screen.surface.refresh()
    assert screen.lines()[1:3] == ['alpha bravo charlie…', '← ━━━━━━────────── →']
    send(screen, wheel(WHEEL_RIGHT, row=2))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta('short\n```\n')))
    await renderer.on_stream_event(PartEndEvent(index=0, part=TextPart(FENCED)))
    screen.surface.refresh()
    assert screen.lines()[1:4] == ['… bravo charlie del…', '…', '← ─━━━━━━───────── →']


def test_a_growing_block_measures_each_line_once() -> None:
    render = partial(render_markdown, thinking=False, colors='truecolor', mark_code=True)
    block = TranscriptBuffer().markdown(render=render, width=20, streaming=True)
    block.write(f'{CODE}{LONG}\n')
    first = block.code_row(0, width=20)
    block.write(f'{CODE}short\n')
    second = block.code_row(0, width=20)
    assert first is not None and second is not None
    assert len(second.run.lines) == 2
    assert second.line is first.line


def test_only_a_markdown_part_marks_code() -> None:
    screen = Screen(width=20, height=16)
    screen.surface.paint(ROWS)
    screen.write(f'{CODE}{LONG}\n')
    assert clicks(screen, 5, 1, 3) == f'?{LONG}', 'a printed line wraps by cell, so a copy joins its rows'


def test_selected_code_is_found_in_the_source() -> None:
    source = f'alpha\n\n```\n{LONG}\n```'
    screen = screen_with(source)
    block = screen.surface.transcript.parts()[0]
    send(screen, *[wheel(WHEEL_RIGHT, row=4)] * 2)
    assert screen.lines()[3] == '…vo charlie delta e…'
    clicks(screen, 6, 4, 2)
    [(part, start, stop)] = screen.surface.selected_spans()
    assert part is block and source[start:stop] == 'charlie'
    screen.now += 1
    clicks(screen, 6, 4, 3)
    [(_, start, stop)] = screen.surface.selected_spans()
    assert (source[start:stop], start) == (LONG, source.index(LONG)), 'not the `alpha` above it'


def test_code_scrolled_off_the_top_counts_towards_repeated_words() -> None:
    prose = [f'line {letter}' for letter in 'abcdefgh']
    source = '\n\n'.join([f'```\n{LONG}\n```', *prose, 'hotel'])
    screen = screen_with(source, height=12)
    assert not any('→' in line for line in screen.lines()), 'the code is off screen'
    row = screen.lines().index('hotel') + 1
    clicks(screen, 2, row, 2)
    [(_, start, stop)] = screen.surface.selected_spans()
    assert (source[start:stop], start) == ('hotel', source.rindex('hotel')), 'not the `hotel` in the code'


def test_a_url_the_edge_cuts_does_not_open() -> None:
    screen = screen_with('```\nab https://x.example/page\n```')
    send(screen, press(8, 2), release(8, 2))
    assert screen.opened == []
    screen.terminal.resize(width=26, height=16)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    send(screen, press(8, 2), release(8, 2))
    assert screen.opened == ['https://x.example/page']


def test_a_reload_keeps_the_offsets() -> None:
    screen = screen_with(FENCED)
    send(screen, wheel(WHEEL_RIGHT, row=2))
    TranscriptBuffer.rebind(screen.surface.transcript)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    assert screen.lines()[1] == '… bravo charlie del…'


def test_a_transcript_from_before_code_panned_pans_once_it_renders_again() -> None:
    screen = screen_with(FENCED)
    transcript = screen.surface.transcript
    [block] = [item for item in transcript._items if isinstance(item, MarkdownBlock)]  # pyright: ignore[reportPrivateUsage]
    for line in block._stream.lines:  # pyright: ignore[reportPrivateUsage]
        del vars(line)['code'], vars(line)['_unwrapped']
    del vars(block)['_offsets'], vars(block)['_runs'], vars(transcript)['pan_code']
    TranscriptBuffer.rebind(transcript)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    assert screen.lines()[1:3] == ['alpha bravo charlie', 'delta echo foxtrot g'], 'its lines were not marked as code'

    screen.terminal.resize(width=22, height=16)
    screen.surface.resize_notice()
    screen.surface.paint(ROWS)
    send(screen, wheel(WHEEL_RIGHT, row=2))
    assert screen.lines()[1] == '… bravo charlie delta…'


def test_a_theme_change_repaints_the_scrollbar_and_ellipsis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('COLORTERM', 'truecolor')
    names = ['default']
    screen = Screen(width=20, height=16)
    with theme.use(lambda: names[0], output=screen.terminal):
        screen.surface.paint(ROWS)
        show(screen.surface, FENCED)
        screen.surface.refresh()
        for name in ('tokyo_night', 'solarized_light'):
            names[0] = name
            start = len(screen.terminal.getvalue())
            screen.surface.paint(ROWS)
            assert screen.lines()[1:4] == ['alpha bravo charlie…', 'short', '← ━━━━━━────────── →']
            painted = Text.from_ansi(screen.terminal.getvalue()[start:])
            colours = {
                char: style.color.name
                for char in '…━─→'
                if (style := painted.get_style_at_offset(Console(), painted.plain.index(char))).color is not None
            }
            muted, accent = theme.color(theme.MUTED).lower(), theme.color(theme.ACCENT).removeprefix('bold ').lower()
            assert colours['…'] == muted
            assert colours['━'] == colours['→'] == accent


def test_evicting_code_lines_releases_all_the_characters_they_were_charged() -> None:
    render = partial(render_markdown, thinking=False, colors='truecolor', mark_code=True)
    block = TranscriptBuffer(max_chars=20).markdown(render=render, width=20)
    for _ in range(50):
        block.write(CODE + 'ab\n')
    assert (block.lines, block.chars) == (10, 20)


@pytest.mark.parametrize('line', ['ab日本語cd👩‍👩‍👧ef🇫🇷gh é́ij', 'plain text of some length'])
def test_clipping_never_splits_a_character_or_changes_the_width(line: str) -> None:
    code = CodeText(Text(line))
    clusters = list(iter_graphemes(line))
    assert code.cells == visible_length(line)
    for offset in range(code.cells):
        for width in range(4, code.cells):
            row = Text.from_ansi(code.paint(offset=offset, width=width, encode=encode)).plain
            assert visible_length(row) <= width
            shown = list(iter_graphemes(row.strip(' …')))
            assert shown in [clusters[start : start + len(shown)] for start in range(len(clusters))]
            if row.endswith('…') and len(row) > 1:
                assert visible_length(row) == width, 'the right ellipsis stays at the edge'


def test_colours_continue_past_the_left_edge() -> None:
    text = Text('red then blue')
    text.stylize('#ff0000', 0, 8)
    painted = CodeText(text).paint(offset=4, width=6, encode=encode)
    assert '\x1b[38;2;255;0;0mhen\x1b[0m' in painted
