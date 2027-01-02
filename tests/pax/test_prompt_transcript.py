"""Bounded transcript replay preserves text, wrapping, and styling, not controls."""

import gc
import io
import re
import weakref
from collections import deque
from collections.abc import Iterable
from typing import cast

import pytest
from rich.color import ColorSystem
from rich.console import Console
from rich.style import Style
from rich.text import Span, Text
from termflow.ansi.utils import visible_length
from termflow.live import ScreenBuffer
from termflow.live.buffer import WIDE_TAIL
from termflow.themes import PALETTES

from pydantic_ai.messages import TextPart
from pydantic_ai_pax.ui.prompt import prompt_transcript
from pydantic_ai_pax.ui.prompt.prompt_transcript import (
    DROP,
    PREVIEW,
    MarkdownBlock,
    TranscriptBuffer,
    TranscriptDecoder,
    render_ansi,
    replay_osc,
    style_prefix,
)
from pydantic_ai_pax.ui.prompt.transcript_view import TranscriptView
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.branding import print_banner
from pydantic_ai_pax.ui.rendering.recolor import recolor


def plain(buffer: TranscriptBuffer, *, width: int = 80, height: int = 24) -> list[str]:
    return [Text.from_ansi(row).plain for row in buffer.frame(width=width, height=height).rows]


def test_completed_lines_partial_tail_and_exact_cell_wrapping() -> None:
    buffer = TranscriptBuffer()
    buffer.write('first\n    indented\n界界x')
    assert plain(buffer, width=6) == ['first', '    in', 'dented', '界界x']
    buffer.write('\n')
    assert plain(buffer)[-1] == ''
    assert plain(buffer, height=2) == ['界界x', '']
    assert all(visible_length(row) <= 6 for row in buffer.frame(width=6, height=24).rows)


def test_style_split_across_writes_and_lines_survives_replay() -> None:
    buffer = TranscriptBuffer()
    buffer.write('\x1b[38;2;229;')
    buffer.write('32;233mPink\npartial')
    snapshot = buffer.frame(width=20, height=10)
    assert '229;32;233' in snapshot.rows[0]
    assert '229;32;233' in snapshot.rows[1]
    assert '229;32;233' in snapshot.continuation_style
    buffer.write('\x1b[0m normal')
    assert plain(buffer) == ['Pink', 'partial normal']
    assert buffer.frame(width=20, height=10).continuation_style == ''


def test_tabs_carriage_returns_crlf_and_non_sgr_controls() -> None:
    buffer = TranscriptBuffer()
    buffer.write('before\rafter\r\n\tindented\n\x1b[2Jliteral')
    assert plain(buffer) == ['after', '        indented', 'literal']
    assert '\x1b[2J' not in ''.join(buffer.frame(width=80, height=24).rows)


@pytest.mark.parametrize(
    ('written', 'shown'),
    [
        ('a\x1bcb', 'ab'),
        ('a\x1b7b\x1b8c', 'abc'),
        ('a\x1b(Bb', 'ab'),
        ('a\x1b[?25l\x1b[2Jb', 'ab'),
        ('a\x9b2Jb', 'a2Jb'),
        ('a\x9d0;t\x9cb', 'a0;tb'),
        ('a\x1b\x1bcb', 'ab'),
        ('a\x1b\x9bcb', 'acb'),
        ('a\x1b[\x1bc2Jb', 'a2Jb'),
        ('a\x1b]\x1bc0;t\x07b', 'a0;t\x07b'),
        ('a\x1b]0;t\x1b]0;u\x07b', 'a0;tb'),
        ('a\x1b\nb', 'a\nb'),
        ('x\x1b\x9b[1mRED', 'x[1mRED'),
        ('a\x1b]0;t\x9b', 'a0;t'),
    ],
)
@pytest.mark.parametrize('split', [False, True])
def test_transcript_drops_other_terminal_controls(*, written: str, shown: str, split: bool) -> None:
    """Not a VCR test: feeds the transcript buffer directly, with no model request."""
    buffer = TranscriptBuffer()
    for chunk in list(written) if split else [written]:
        buffer.write(chunk)
    buffer.write('\n')
    assert '\n'.join(plain(buffer)).rstrip('\n') == shown.replace('\x07', '')
    rows = ''.join(buffer.frame(width=80, height=24).rows)
    assert not any(control in rows for control in ('\x1bc', '\x1b7', '\x1b8', '\x1b(', '\x1b[2J', '\x9b', '\x9d'))


@pytest.mark.parametrize('split', [False, True])
def test_transcript_keeps_styles_and_hyperlinks_among_dropped_controls(*, split: bool) -> None:
    """Not a VCR test: feeds the transcript buffer directly, with no model request."""
    buffer = TranscriptBuffer()
    value = '\x1bc\x1b[1m\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\\x1b[0m\x1b7\n'
    for chunk in list(value) if split else [value]:
        buffer.write(chunk)
    text = Text.from_ansi(buffer.frame(width=80, height=24).rows[0])
    style = text.get_style_at_offset(Console(), 0)
    assert text.plain == 'link'
    assert style.bold
    assert style.link == 'https://example.com'


def test_a_malformed_osc_does_not_hide_the_unfinished_line() -> None:
    """Not a VCR test: feeds the transcript buffer directly, with no model request."""
    buffer = TranscriptBuffer()
    buffer.write('a\x1b]0;t\x1b]0;u\x07b')
    assert plain(buffer) == ['a0;tb']


def test_clear_forgets_lines_partial_tail_and_style() -> None:
    buffer = TranscriptBuffer()
    buffer.write('\x1b[1mold\npartial')
    buffer.clear()
    assert plain(buffer) == ['']
    buffer.write('new\n')
    snapshot = buffer.frame(width=80, height=24)
    assert [Text.from_ansi(row).plain for row in snapshot.rows] == ['new', '']
    assert snapshot.continuation_style == ''


@pytest.mark.parametrize('terminator', ['\x07', '\x1b\\'])
@pytest.mark.parametrize('split', [False, True])
def test_hyperlinks_survive_wrapping_and_replay(*, terminator: str, split: bool) -> None:
    buffer = TranscriptBuffer()
    value = f'\x1b]8;id=pr;https://example.com{terminator}PR #1006'
    for chunk in list(value) if split else [value]:
        buffer.write(chunk)
    snapshot = buffer.frame(width=4, height=10)
    assert plain(buffer, width=4) == ['PR #', '1006']
    console = Console()
    for row in snapshot.rows:
        text = Text.from_ansi(row)
        assert text.get_style_at_offset(console, 0).link == 'https://example.com'
        assert row.endswith('\x1b]8;;\x1b\\')
    assert '\x1b]' not in snapshot.continuation_style
    buffer.write(f'\x1b]8;;{terminator} plain\nnext')
    snapshot = buffer.frame(width=80, height=10)
    assert plain(buffer) == ['PR #1006 plain', 'next']
    text = Text.from_ansi(snapshot.rows[0])
    assert text.get_style_at_offset(console, 0).link == 'https://example.com'
    assert text.get_style_at_offset(console, 9).link is None
    assert '\x1b]' not in snapshot.rows[1]


@pytest.mark.parametrize('payload', ['52;c;Y2xpcGJvYXJk', '0;title', '8;malformed', '8;;https://bad\x01url'])
def test_replay_drops_other_or_malformed_osc(*, payload: str) -> None:
    match = re.fullmatch(r'\x1b\]([^\x07\x1b]*)\x1b\\', f'\x1b]{payload}\x1b\\')
    assert match is not None
    assert replay_osc(match) == ''
    buffer = TranscriptBuffer()
    buffer.write(f'before\x1b]{payload}\x1b\\after')
    snapshot = buffer.frame(width=80, height=10)
    assert plain(buffer) == ['beforeafter']
    assert '\x1b]' not in ''.join(snapshot.rows)


def test_link_style_prefix_restores_only_sgr() -> None:
    prefix = style_prefix(Style(color='red', link='https://example.com'))
    assert prefix == '\x1b[31m'


def test_limits_cover_completed_and_unterminated_lines() -> None:
    buffer = TranscriptBuffer(max_lines=2, max_chars=10)
    buffer.write('one\ntwo\nthree\n')
    assert plain(buffer) == ['two', 'three', '']
    buffer.write('four\nfive\n')
    assert plain(buffer) == ['four', 'five', '']
    buffer.write('0123456789ABCD')
    assert plain(buffer)[-1] == '456789ABCD'
    buffer.write('\n')
    assert plain(buffer) == ['456789ABCD', '']
    buffer.write('x' * 20 + '\n')
    assert plain(buffer) == ['x' * 10, '']


@pytest.mark.parametrize(('lines', 'chars'), [(0, 1), (1, 0)])
def test_invalid_limits(lines: int, chars: int) -> None:
    with pytest.raises(ValueError, match='positive'):
        TranscriptBuffer(max_lines=lines, max_chars=chars)


def test_empty_buffer_has_a_writer_position() -> None:
    assert plain(TranscriptBuffer()) == ['']


def test_replay_never_executes_embedded_control_characters() -> None:
    buffer = TranscriptBuffer()
    buffer.write('a\bb\x07c')
    replay = ''.join(buffer.frame(width=20, height=10).rows)
    assert '\b' not in replay and '\x07' not in replay


def test_wide_character_in_one_column_cannot_scroll_the_replayed_screen() -> None:
    buffer = TranscriptBuffer()
    buffer.write('界x')
    assert all(visible_length(row) <= 1 for row in buffer.frame(width=1, height=10).rows)
    assert plain(buffer) == ['界x']


def test_zwj_emoji_sequence_is_one_cluster_in_rows_and_cells() -> None:
    """Not a VCR test: transcript row folding is local rendering with no model request."""
    family = '\U0001f468\u200d\U0001f469\u200d\U0001f467'
    buffer = TranscriptBuffer()
    buffer.write(f'ab{family}c')
    rows = buffer.frame(width=3, height=10).rows
    assert [Text.from_ansi(row).plain for row in rows] == ['ab', f'{family}c']
    frame = ScreenBuffer(3, 1)
    assert frame.region().ansi(0, 0, rows[1]) == 3
    assert frame.chars == [family, WIDE_TAIL, 'c']


def test_replay_keeps_joiners_and_direction_marks_but_not_overrides() -> None:
    """Not a VCR test: transcript row folding is local rendering with no model request."""
    buffer = TranscriptBuffer()
    buffer.write('می\u200cخواهم \u200eשלום\u200f! \u061cمرحبا \u202eevil')
    assert plain(buffer, width=80) == ['می\u200cخواهم \u200eשלום\u200f! \u061cمرحبا ?evil']


def test_rows_fit_by_termflow_width_even_where_rich_measures_wider() -> None:
    """Not a VCR test: transcript row folding is local rendering with no model request."""
    buffer = TranscriptBuffer()
    text = '\u0938\u094d\u0924\u094d\u0930\u0940X'
    buffer.write(text)
    assert ''.join(plain(buffer, width=3)) == text


def test_partial_truncation_never_splits_ansi_tokens() -> None:
    buffer = TranscriptBuffer(max_chars=8)
    buffer.write('prefix\x1b[31mTAIL')
    assert plain(buffer) == ['TAIL']
    assert '\x1b[31m' in buffer.frame(width=40, height=10).rows[0]
    buffer.write('\nnext')
    assert plain(buffer) == ['TAIL', 'next']
    assert '\x1b[31m' in buffer.frame(width=40, height=10).rows[-1]


def test_partial_escape_is_retained_until_completed_without_leaking_bytes() -> None:
    buffer = TranscriptBuffer(max_chars=4)
    buffer.write('prefix\x1b[38;2;229;')
    assert '[38;' not in ''.join(plain(buffer))
    buffer.write('32;233mTAIL')
    assert plain(buffer) == ['TAIL']
    assert '229;32;233' in buffer.frame(width=40, height=10).rows[0]


def test_malformed_unbounded_control_cannot_grow_the_partial_cache() -> None:
    buffer = TranscriptBuffer(max_chars=4)
    buffer.write('prefix\x1b[' + '1;' * 3000)
    buffer.write('still an unclosed control')
    assert plain(buffer) == ['efix']
    buffer.write('\nnext')
    assert plain(buffer) == ['efix', 'next']


def test_replay_ignores_richs_previously_cached_16_color_encoding() -> None:

    style = Style(color='#e520e9', bold=True)
    assert '\x1b[1;95m' in style.render('cached', color_system=ColorSystem.STANDARD)
    assert '38;2;229;32;233' in render_ansi(text='replay', style=style)


def test_capture_forwards_and_restores_console_on_error() -> None:

    output = io.StringIO()
    console = Console(file=output)
    buffer = TranscriptBuffer()
    with pytest.raises(ValueError):
        with buffer.capture(console):
            assert not console.file.isatty()
            console.print('startup notice')
            console.file.flush()
            raise ValueError('startup failed')
    assert console.file is output
    assert output.getvalue() == 'startup notice\n'
    assert plain(buffer) == ['startup notice', '']
    assert not output.closed


@pytest.mark.parametrize('terminator', ['\x07', '\x1b\\'])
@pytest.mark.parametrize('split', [False, True])
def test_palette_controls_never_become_transcript_text(terminator: str, split: bool) -> None:
    buffer = TranscriptBuffer()
    buffer.write('\x1b[31mbefore')
    for payload in ('11;#0a1929', '10;#d6eaf8', '4;0;#0a1929', '104', '111', '110'):
        control = f'\x1b]{payload}{terminator}'
        chunks = list(control) if split else [control]
        for chunk in chunks:
            buffer.write(chunk)
            assert plain(buffer) == ['before']
    buffer.write(' after\nnext')
    assert plain(buffer) == ['before after', 'next']
    assert '\x1b[31m' in buffer.frame(width=80, height=24).rows[1]


def test_real_palette_output_is_forwarded_but_not_replayed() -> None:
    buffer = TranscriptBuffer()
    output = io.StringIO()
    console = Console(file=output)
    with buffer.capture(console):
        theme.apply('github_light', output=console.file)
        console.print('conversation')
        theme.apply('default', output=console.file)
    assert '\x1b]' in output.getvalue()
    assert plain(buffer) == ['conversation', '']


def test_adjacent_palette_controls_do_not_swallow_visible_text() -> None:
    buffer = TranscriptBuffer()
    buffer.write('before\x1b]11;#ffffff\x07middle\x1b]104\x07after\n')
    assert plain(buffer) == ['beforemiddleafter', '']


def test_colour_reset_does_not_close_a_hyperlink_across_lines() -> None:
    buffer = TranscriptBuffer()
    buffer.write('\x1b]8;;https://example.com\x1b\\\x1b[31mred\x1b[0m plain\nnext')
    console = Console()
    for row in buffer.frame(width=80, height=10).rows:
        text = Text.from_ansi(row)
        for index in range(len(text)):
            assert text.get_style_at_offset(console, index).link == 'https://example.com'
    buffer.write('\x1b]8;;\x1b\\ unlinked')
    text = Text.from_ansi(buffer.frame(width=80, height=10).rows[-1])
    assert text.get_style_at_offset(console, -1).link is None


def _block(buffer: TranscriptBuffer, *, width: int = 40, streaming: bool = False) -> MarkdownBlock:
    def render(*, source: str, width: int) -> str:
        return f'rendered at {width}: {source}\n'

    return buffer.markdown(render=render, width=width, streaming=streaming)


def test_markdown_part_starts_on_its_own_row_and_keeps_its_id() -> None:
    buffer = TranscriptBuffer()
    buffer.write('tool header')
    block = _block(buffer, streaming=True)
    assert buffer.ids() == range(0, 3)
    block.extend('**hi**')
    block.write('streamed\npartial')
    block.flush()
    buffer.write('after\n')
    assert plain(buffer, width=40) == ['tool header', 'streamed', 'partial', 'after', '']
    assert plain(buffer, width=7) == ['tool he', 'ader', 'streame', 'd', 'partial', 'after', ''], (
        'a part still streaming wraps its streamed rows at a new width'
    )
    block.end()
    assert plain(buffer, width=30) == ['tool header', 'rendered at 30: **hi**', 'after', '']
    assert [Text.from_ansi(row).plain for row in buffer.rows(1, width=40)] == ['rendered at 40: **hi**'], (
        'shown at another width while streaming, so its streamed rows may mix widths'
    )


def test_printed_skips_output_already_in_scrollback_and_cleared_output() -> None:
    buffer = TranscriptBuffer()
    buffer.write('startup\n')
    buffer.mark_printed()
    buffer.write('\tconversation\n')
    block = _block(buffer)
    block.extend('answer')
    block.write('answer\n')
    buffer.clear()
    buffer.write('after clear\n')
    # Rich 15.0.0's `from_ansi` keeps a trailing newline (https://github.com/Textualize/rich/pull/4076).
    assert [Text.from_ansi(line).plain for line in buffer.printed(width=40).splitlines()] == ['after clear']
    assert buffer.printed(width=40) == ''
    block.freeze()
    assert plain(buffer) == ['after clear', '']


def test_markdown_parts_count_towards_the_line_limit() -> None:
    buffer = TranscriptBuffer(max_lines=2)
    _block(buffer)
    buffer.write('one\ntwo\n')
    assert buffer.ids() == range(1, 4)
    assert plain(buffer) == ['one', 'two', '']


def test_line_limit_counts_every_line_of_a_markdown_part() -> None:
    buffer = TranscriptBuffer(max_lines=3)
    for answer in ('a', 'b'):
        block = _block(buffer)
        block.extend(answer)
        block.write(f'{answer}1\n{answer}2\n')
    assert plain(buffer, width=40) == ['b1', 'b2', '']


def test_decoding_shares_styles_between_spans_without_a_new_link() -> None:
    text = TranscriptDecoder().decode_line('\x1b[31mone\x1b[0m \x1b[31mtwo')
    assert text.spans[0].style is text.spans[1].style, 'a style per span costs each retained line'


def test_oversized_markdown_keeps_a_bounded_tail_and_does_not_evict_itself() -> None:
    buffer = TranscriptBuffer(max_chars=10, max_lines=2)
    block = _block(buffer)
    block.extend('source much larger than the limit')
    block.extend('ignored after freezing')
    assert block.source is None
    block.write('one\ntwo\nthree\n')
    assert plain(buffer, width=40) == ['two', 'three', '']
    block.write('four\n')
    assert plain(buffer, width=40) == ['three', 'four', ''], 'a same-length tail still invalidates its cache'
    block.write('pending-too-long')
    assert block.chars <= 10
    assert plain(buffer, width=40) == ['g-too-long', '']
    buffer.write('new\nnext\n')
    block.write('evicted block still receiving output')
    assert plain(buffer, width=40) == ['new', 'next', '']


def test_a_long_preview_cannot_evict_the_lines_it_is_shown_after() -> None:
    """A preview is replaced at its newline or fence, so only what replaces it may push lines out."""
    buffer = TranscriptBuffer(max_lines=4, max_chars=30)
    block = _block(buffer)
    block.write('a\nb\n')
    block.write(f'{PREVIEW}1\n2\n3\n4\n5\n{"p" * 20}')
    assert plain(buffer, width=40) == ['a', 'b', '4', '5', 'p' * 20, ''], 'the preview prunes itself to what is left'
    block.write(f'{DROP}c\n')
    assert plain(buffer, width=40) == ['a', 'b', 'c', '']


def test_a_preview_left_by_an_aborted_part_counts_against_the_budget() -> None:
    """Nothing replaces it once the part freezes, so it stays, and repeated cancels must not grow past the limit."""
    buffer = TranscriptBuffer(max_chars=20)
    for _ in range(4):
        block = _block(buffer)
        block.write(f'{PREVIEW}{"p" * 9}')
        block.abort()
    assert plain(buffer, width=40) == ['p' * 9, 'p' * 9, '']


def test_a_part_over_the_budget_still_replaces_its_preview() -> None:
    """Dropping the source to stay in budget must not keep the preview, or its replacement shows it twice."""
    buffer = TranscriptBuffer(max_chars=20)
    block = _block(buffer)
    block.extend('hello')
    block.write(f'{PREVIEW}hello')
    block.extend(' ' * 20)
    assert block.source is None
    block.write(f'{DROP}hello\n')
    assert plain(buffer, width=40) == ['hello', '']


def test_markdown_drops_source_when_rendered_output_exceeds_the_shared_budget() -> None:
    buffer = TranscriptBuffer(max_chars=10)
    block = _block(buffer)
    block.extend('source')
    block.write('answer\n')
    assert block.source is None
    assert plain(buffer, width=40) == ['answer', '']


class _PreLiveTranscript:
    """The pre-1.0 runtime state: styled Text lines and an unfinished ANSI stream.

    It deliberately has no live-panel methods, including `mark_printed`.
    """

    def __init__(self, *, pending: str = 'pending\x1b[32', discard: bool = False) -> None:
        self.max_lines = 2000
        self.max_chars = 1_000_000
        self._lines = deque([Text.from_ansi('\x1b[31mold output\x1b[0m')])
        self._pending = pending
        self._chars = len(self._lines[0])
        self._discard_until_newline = discard
        self._decoder = TranscriptDecoder()


def test_pre_live_transcript_migrates_in_place_preserving_styles_and_partial_ansi() -> None:
    legacy = _PreLiveTranscript()
    retained = cast(TranscriptBuffer, legacy)
    transcript = TranscriptBuffer.rebind(retained)
    assert transcript is retained
    assert type(transcript) is TranscriptBuffer
    assert transcript.max_lines == 2000 and transcript.max_chars == 1_000_000
    assert plain(transcript) == ['old output', 'pending']
    assert '\x1b[31m' in transcript.frame(width=80, height=24).rows[0]
    transcript.write('m green\x1b[0m\n')
    assert plain(transcript) == ['old output', 'pending green', '']
    assert '\x1b[32m' in transcript.frame(width=80, height=24).rows[1]
    # Rich 15.0.0's `from_ansi` keeps a trailing newline (https://github.com/Textualize/rich/pull/4076).
    printed = [Text.from_ansi(line).plain for line in transcript.printed(width=80).splitlines()]
    assert printed == ['pending green'], 'old output was already emitted'
    output = io.StringIO()
    console = Console(file=output)
    with transcript.capture(console):
        console.print('after reload')
    assert console.file is output
    assert output.getvalue() == 'after reload\n'
    assert plain(transcript) == ['old output', 'pending green', 'after reload', '']
    assert transcript.printed(width=80) == '', 'capture does not duplicate lifecycle output'


def test_pre_live_transcript_preserves_discarding_a_malformed_escape() -> None:
    legacy = _PreLiveTranscript(pending='', discard=True)
    transcript = TranscriptBuffer.rebind(cast(TranscriptBuffer, legacy))
    transcript.write('discarded')
    assert plain(transcript) == ['old output', '']
    transcript.write('discarded\nnew\n')
    assert plain(transcript) == ['old output', '', 'new', '']


def test_live_transcript_rebinds_nested_markdown_state_without_resetting_output() -> None:
    transcript = TranscriptBuffer(max_lines=3)
    transcript.write('notice\n')
    block = _block(transcript)
    block.extend('answer')
    block.write(f'answer\n{PREVIEW}mo')
    # Blocks from before parts ended had neither flag; a reload happens between turns.
    del vars(block)['streaming'], vars(block)['_resized_while_streaming']
    for _ in range(2):
        assert TranscriptBuffer.rebind(transcript) is transcript
        assert plain(transcript, width=40) == ['notice', 'answer', 'mo', '']
    block.extend(' more')
    block.write(f'{DROP}more\n')
    assert plain(transcript, width=40) == ['notice', 'answer', 'more', '']
    assert plain(transcript, width=30) == ['notice', 'rendered at 30: answer more', '']
    transcript.max_lines = 1
    transcript.write('latest\n')
    assert plain(transcript, width=40) == ['latest', '']
    assert transcript.printed(width=40) == 'latest\n'


def test_rebind_prunes_a_transcript_over_its_line_limit() -> None:
    transcript = TranscriptBuffer(max_lines=3)
    transcript.write('one\ntwo\nthree\n')
    transcript.max_lines = 1
    TranscriptBuffer.rebind(transcript)
    assert plain(transcript) == ['three', '']


@pytest.mark.parametrize('repaint', ['width', 'theme'])
def test_markdown_repaint_respects_configured_character_and_line_limits(repaint: str) -> None:
    transcript = TranscriptBuffer(max_chars=8, max_lines=1)

    def render(*, source: str, width: int) -> str:
        return 'one\ntwo\nthree\n'

    block = transcript.markdown(render=render, width=40)
    block.extend('x')
    block.write('ok\n')
    assert plain(transcript, width=40) == ['ok', '']
    with theme.use(lambda: 'github_light' if repaint == 'theme' else 'default'):
        assert plain(transcript, width=20 if repaint == 'width' else 40) == ['three', '']


def _painted(text: str) -> TranscriptBuffer:
    buffer = TranscriptBuffer()
    buffer.write(text)
    return buffer


def _printed(styles: list[Style]) -> str:
    """Truecolor output, not `console.print`: Rich reuses an SGR another test cached on a shared style."""
    return ''.join(render_ansi(text=f'line {index}', style=style) + '\n' for index, style in enumerate(styles))


def _colours(rows: Iterable[str]) -> list[tuple[str | None, str | None]]:
    console = Console()
    styles = [Text.from_ansi(row).get_style_at_offset(console, 0) for row in rows if row]
    return [
        (None if style.color is None else style.color.name, None if style.bgcolor is None else style.bgcolor.name)
        for style in styles
    ]


TOKYO_MUTED = '#84889d'
"""tokyo_night's muted slot 8, `#414868`, raised to 4.5:1 on its background."""


def test_styled_lines_repaint_in_a_newly_selected_theme_and_back() -> None:
    styles = [
        Style(color=theme.color(theme.MUTED)),
        Style(bgcolor=theme.diff_theme().addition),
        Style(color='green'),
        Style(color='#123456', bgcolor='#abcdef'),
        Style(bold=True),
    ]
    buffer = _painted(_printed(styles))
    original = _colours(buffer.frame(width=80, height=24).rows)
    with theme.use(lambda: 'tokyo_night'):
        expected = [
            (TOKYO_MUTED, None),
            (None, theme.diff_theme().addition.lower()),
            ('color(2)', None),
            ('#123456', '#abcdef'),
            (None, None),
        ]
        assert _colours(buffer.frame(width=80, height=24).rows) == expected
        assert _colours(buffer.printed(width=80).splitlines()) == expected
    assert _colours(buffer.frame(width=80, height=24).rows) == original
    assert plain(buffer) == [f'line {index}' for index in range(5)] + ['']


def test_palette_output_repaints_in_another_palette_or_the_default_theme() -> None:
    light = PALETTES['github_light']
    tokyo = PALETTES['tokyo_night']
    with theme.use(lambda: 'github_light'):
        styles = [
            Style(color=theme.color(theme.MUTED)),
            Style(color=light.ansi[2], bgcolor=light.bg),
            Style(color=theme.color(theme.ERROR)),
        ]
        buffer = _painted(_printed(styles))
    with theme.use(lambda: 'tokyo_night'):
        assert _colours(buffer.frame(width=80, height=24).rows) == [
            (TOKYO_MUTED, None),
            (tokyo.ansi[2], tokyo.bg),
            (tokyo.ansi[1], None),
        ]
    assert _colours(buffer.frame(width=80, height=24).rows) == [
        (theme.GREY.lower(), None),
        ('color(2)', 'default'),
        (theme.CALCIUM.lower(), None),
    ]


def test_a_retained_prompt_background_repaints_in_the_theme_now_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A palette's prompt tint becomes another palette's, and goes under the default theme without a reported background."""
    monkeypatch.setenv('COLORTERM', 'truecolor')
    with theme.use(lambda: 'tokyo_night'):
        buffer = _painted(_printed([Style(bold=True, bgcolor=theme.prompt_background())]))
    with theme.use(lambda: 'github_light'):
        assert _colours(buffer.frame(width=80, height=24).rows) == [(None, '#f6f6f7')]
    assert _colours(buffer.frame(width=80, height=24).rows) == [(None, 'default')]


def test_a_retained_prompt_repaints_with_the_terminal_tint_under_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('COLORTERM', 'truecolor')
    with theme.use(lambda: 'default', background='#000000', reported=True):
        from_default = _painted(_printed([Style(bold=True, bgcolor=theme.prompt_background())]))
        with theme.use(lambda: 'tokyo_night'):
            from_palette = _painted(_printed([Style(bold=True, bgcolor=theme.prompt_background())]))
            assert _colours(from_default.frame(width=80, height=24).rows) == [(None, '#2e303f')]
        assert _colours(from_palette.frame(width=80, height=24).rows) == [(None, '#1f1f1f')]
        assert _colours(from_default.frame(width=80, height=24).rows) == [(None, '#1f1f1f')]
        with theme.use(lambda: 'github_light'):
            assert _colours(from_palette.frame(width=80, height=24).rows) == [(None, '#f6f6f7')]


def test_recolor_accepts_spans_styled_by_name() -> None:
    text = Text('muted', spans=[Span(0, 5, f'bold {theme.GREY}')])
    themed = recolor(text, source='default', target='tokyo_night')
    style = themed.spans[0].style
    assert isinstance(style, Style)
    assert style.bold and style.color is not None and style.color.name == TOKYO_MUTED
    assert text.spans[0].style == f'bold {theme.GREY}', 'the retained line is unchanged'


def test_recolor_to_default_follows_the_terminal_background() -> None:
    text = Text('muted', spans=[Span(0, 5, TOKYO_MUTED)])
    for background, shade in (('#FFFFFF', '#6c6c6c'), ('#000000', theme.GREY.lower())):
        with theme.use(lambda: 'default', background=background):
            style = recolor(text, source='tokyo_night', target='default').spans[0].style
        assert isinstance(style, Style) and style.color is not None
        assert style.color.name == shade


def test_rebind_assumes_the_current_theme_for_lines_retained_without_one() -> None:
    transcript = _painted(_printed([Style(color=theme.color(theme.MUTED))]))
    block = _block(transcript)
    block.write(_printed([Style(color=theme.color(theme.MUTED))]))
    block.freeze()
    unfinished = _printed([Style(color=theme.color(theme.MUTED))]).removesuffix('\n')
    block.write(unfinished)
    transcript.write(unfinished)
    stream = cast(object, vars(block)['_stream'])
    lines = [*cast(deque[object], vars(transcript)['_items']), *cast(list[object], vars(stream)['lines'])]
    for line in lines:
        vars(line).pop('theme_name', None)
    vars(transcript).pop('_pending_theme')
    vars(stream).pop('pending_theme')
    with theme.use(lambda: 'tokyo_night'):
        TranscriptBuffer.rebind(transcript)
        assert _colours(transcript.frame(width=80, height=24).rows) == [(theme.GREY.lower(), None)] * 4
    assert _colours(transcript.frame(width=80, height=24).rows) == [(theme.GREY.lower(), None)] * 4


def test_an_unfinished_line_keeps_the_theme_it_started_in() -> None:
    selected = ['default']
    with theme.use(lambda: selected[0]):
        buffer = _painted(_printed([Style(color=theme.color(theme.MUTED))]).removesuffix('\n'))
        selected[0] = 'tokyo_night'
        assert _colours(buffer.frame(width=80, height=24).rows) == [(TOKYO_MUTED, None)]
        buffer.write(' done\n' + _printed([Style(color=theme.color(theme.MUTED))]))
        assert _colours(buffer.frame(width=80, height=24).rows) == [(TOKYO_MUTED, None)] * 2
        selected[0] = 'default'
        assert _colours(buffer.frame(width=80, height=24).rows) == [(theme.GREY.lower(), None)] * 2
    assert plain(buffer) == ['line 0 done', 'line 0', '']


def test_an_unfinished_markdown_line_keeps_the_theme_it_started_in() -> None:
    buffer = TranscriptBuffer()
    block = _block(buffer)
    block.write(_printed([Style(color=theme.color(theme.MUTED))]).removesuffix('\n'))
    block.freeze()
    with theme.use(lambda: 'tokyo_night'):
        assert _colours(buffer.rows(0, width=80)) == [(TOKYO_MUTED, None)]
        block.write(' more\nnext')
        assert _colours(buffer.rows(0, width=80)) == [(TOKYO_MUTED, None), (None, None)]


def test_branding_keeps_its_colours_when_the_theme_changes() -> None:
    buffer = TranscriptBuffer()
    console = Console(file=io.StringIO(), force_terminal=True, color_system='truecolor', width=20)
    with buffer.capture(console):
        print_banner(console)
    with theme.branded():
        buffer.write(render_ansi(text='logo', style=Style(color=theme.LITHIUM)) + '\n')
    buffer.write(render_ansi(text='accent', style=Style.parse(theme.color(theme.ACCENT))) + '\n')
    banner = _colours(buffer.frame(width=20, height=24).rows)[0]
    with theme.use(lambda: 'tokyo_night'):
        assert _colours(buffer.frame(width=20, height=24).rows) == [
            banner,
            (theme.LITHIUM.lower(), None),
            (PALETTES['tokyo_night'].ansi[12], None),
        ]


def test_transcript_drops_tmux_passthrough_and_title_stack_controls() -> None:
    buffer = TranscriptBuffer()
    buffer.write('hello \x1bPtmux;\x1b\x1b]9;Task finished.\x07\x1b\\\x1b[22;0t\x1b]0;Tab\x07\x1b[23;0tworld\n')
    assert [Text.from_ansi(row).plain for row in buffer.frame(width=80, height=5).rows] == ['hello world', '']


def test_transcript_split_tmux_passthrough_preserves_following_text() -> None:
    buffer = TranscriptBuffer()
    buffer.write('before \x1bPtmux;\x1b\x1b]9;Task finished.\x07')
    buffer.write('\x1b\\after\n')
    assert [Text.from_ansi(row).plain for row in buffer.frame(width=80, height=5).rows] == ['before after', '']

    block = _block(buffer)
    block.write('part \x1bPtmux;\x1b\x1b]9;4;3\x07')
    block.write('\x1b\\done\n')
    block.freeze()
    assert [Text.from_ansi(row).plain for row in buffer.rows(1, width=80)] == ['part done']


def _cached_rows(buffer: TranscriptBuffer) -> int:
    return buffer._cached_rows  # pyright: ignore[reportPrivateUsage]


def _expandable_block(
    buffer: TranscriptBuffer,
    *,
    summary: str,
    expanded_text: str,
    calls: list[int],
    index: int,
    width: int = 40,
) -> MarkdownBlock:
    def render(*, source: str, width: int) -> str:
        del source, width
        calls.append(-1 - index)
        return summary

    def expanded(*, source: str, width: int) -> str:
        del width
        calls.append(index)
        return source

    block = buffer.markdown(render=render, width=width, expanded=expanded)
    block.extend(expanded_text)
    block.write(summary)
    return block


def test_expanded_markdown_row_caches_stay_within_line_budget() -> None:
    buffer = TranscriptBuffer(max_lines=12, max_chars=10_000)
    calls: list[int] = []
    blocks: list[MarkdownBlock] = []
    for index in range(6):
        body = '\n'.join(f'b{index}-line-{line}' for line in range(5)) + '\n'
        blocks.append(
            _expandable_block(buffer, summary=f'summary {index}\n', expanded_text=body, calls=calls, index=index)
        )

    assert buffer.toggle_details() is True
    for index in range(len(blocks)):
        rows = buffer.rows(index, width=40)
        flags = buffer.continued(index, width=40)
        assert [Text.from_ansi(row).plain for row in rows] == [f'b{index}-line-{line}' for line in range(5)]
        assert flags == (False,) * 5
        assert _cached_rows(buffer) <= buffer.max_lines

    # Most recently used blocks hit cache without re-rendering; evicted older blocks re-render identically.
    calls_before = len(calls)
    assert [Text.from_ansi(row).plain for row in buffer.rows(5, width=40)] == [f'b5-line-{line}' for line in range(5)]
    assert len(calls) == calls_before

    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=40)] == [f'b0-line-{line}' for line in range(5)]
    assert calls[-1] == 0
    assert _cached_rows(buffer) <= buffer.max_lines

    # Scrolling through evicted blocks via TranscriptView preserves rows, wrap joins, and cache budget.
    view = TranscriptView(buffer)
    bottom = [Text.from_ansi(row).plain for row in view.window(width=40, height=5)]
    assert bottom == ['b5-line-1', 'b5-line-2', 'b5-line-3', 'b5-line-4', '']
    assert view.joins() == (False,) * 6
    view.scroll(26)
    top = [Text.from_ansi(row).plain for row in view.window(width=40, height=5)]
    assert top == ['b0-line-0', 'b0-line-1', 'b0-line-2', 'b0-line-3', 'b0-line-4']
    assert view.joins() == (False,) * 6
    assert _cached_rows(buffer) <= buffer.max_lines


def test_frame_only_caches_blocks_needed_for_painted_height() -> None:
    buffer = TranscriptBuffer(max_lines=20, max_chars=10_000)
    calls: list[int] = []
    blocks: list[MarkdownBlock] = []
    for index in range(6):
        body = '\n'.join(f'b{index}-r{line}' for line in range(4)) + '\n'
        blocks.append(
            _expandable_block(buffer, summary=f'summary {index}\n', expanded_text=body, calls=calls, index=index)
        )

    assert buffer.toggle_details() is True

    # height=1 only needs the trailing pending line; no Markdown block should render or cache rows.
    assert plain(buffer, width=40, height=1) == ['']
    assert calls == []

    # height=3 only needs a tail slice of the last block plus the trailing pending line.
    assert plain(buffer, width=40, height=3) == ['b5-r2', 'b5-r3', '']
    assert calls == [5]
    assert all(index not in calls for index in range(len(blocks) - 1))

    # height=5 paints all of the last block + trailing line, still skipping blocks 0..4.
    assert plain(buffer, width=40, height=5) == ['b5-r0', 'b5-r1', 'b5-r2', 'b5-r3', '']
    assert calls == [5]
    assert all(index not in calls for index in range(len(blocks) - 1))


def test_row_cache_keeps_the_block_just_read_while_evicting_older_blocks() -> None:
    buffer = TranscriptBuffer(max_lines=4, max_chars=10_000)
    calls: list[int] = []
    _expandable_block(buffer, summary='s\n', expanded_text='ok1\nok2\n', calls=calls, index=0, width=40)
    _expandable_block(
        buffer,
        summary='b\n',
        expanded_text='0123456789ab\ncdefghijklmn\n',
        calls=calls,
        index=1,
        width=40,
    )
    assert buffer.toggle_details() is True
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=4)] == ['ok1', 'ok2']

    big_rows = buffer.rows(1, width=4)
    big_flags = buffer.continued(1, width=4)
    assert [Text.from_ansi(row).plain for row in big_rows] == ['0123', '4567', '89ab', 'cdef', 'ghij', 'klmn']
    assert big_flags == (False, True, True, False, True, True)

    # The oversized block stays cached across the rows()/continued() pair, so neither
    # re-renders; the older block was evicted to keep only the just-read block's rows.
    assert calls == [0, 1]
    assert buffer.rows(1, width=4) == tuple(big_rows)
    assert buffer.continued(1, width=4) == big_flags
    assert calls == [0, 1]
    assert _cached_rows(buffer) == 6
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=4)] == ['ok1', 'ok2']
    assert calls[-1] == 0


def test_row_cache_drops_expandable_blocks_when_details_toggle_off() -> None:
    buffer = TranscriptBuffer(max_lines=4, max_chars=10_000)
    calls: list[int] = []
    _expandable_block(buffer, summary='s\n', expanded_text='ok1\nok2\n', calls=calls, index=0, width=40)
    plain_block = _block(buffer, width=40)
    plain_block.extend('note')
    plain_block.write('note\n')

    assert buffer.toggle_details() is True
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=4)] == ['ok1', 'ok2']
    assert [Text.from_ansi(row).plain for row in buffer.rows(1, width=40)] == ['note']

    assert buffer.toggle_details() is False
    # The non-expandable block keeps its cache; the expandable one renders again and equally.
    assert _cached_rows(buffer) == 1
    assert [Text.from_ansi(row).plain for row in buffer.rows(1, width=40)] == ['note']
    # The expandable block re-renders collapsed, exactly once (marker -1 - index).
    seen = len(calls)
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=40)] == ['s']
    assert calls[seen:] == [-1]


def test_row_cache_drops_a_cleared_blocks_cache() -> None:
    buffer = TranscriptBuffer(max_lines=4, max_chars=10_000)
    plain_block = _block(buffer, width=40)
    plain_block.extend('note')
    plain_block.write('note\n')
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=40)] == ['note']

    plain_block.clear()
    assert _cached_rows(buffer) == 0
    assert buffer.rows(0, width=40) == ()


def test_clear_drops_earlier_caches_and_keeps_the_current_block() -> None:
    keep_buf = TranscriptBuffer(max_lines=10, max_chars=10_000)
    _block(keep_buf, width=40).write('first\n')
    _block(keep_buf, width=40).write('last\ntail\n')
    assert [Text.from_ansi(row).plain for row in keep_buf.rows(0, width=40)] == ['first']
    assert [Text.from_ansi(row).plain for row in keep_buf.rows(1, width=40)] == ['last', 'tail']

    keep_buf.clear(keep_current=True)
    # Only the kept block's two rows remain; keeping the evicted block instead would leave one.
    assert _cached_rows(keep_buf) == 2
    assert [Text.from_ansi(row).plain for row in keep_buf.rows(keep_buf.end - 1, width=40)] == ['last', 'tail']
    keep_buf.clear()
    assert _cached_rows(keep_buf) == 0


def test_paint_reads_do_not_evict_each_other_and_trim_after_the_paint() -> None:
    buffer = TranscriptBuffer(max_lines=4, max_chars=10_000)
    calls: list[int] = []
    _expandable_block(buffer, summary='old\n', expanded_text='o1\no2\no3\n', calls=calls, index=0, width=40)
    _expandable_block(buffer, summary='s\n', expanded_text='a1\na2\na3\n', calls=calls, index=1, width=40)
    _expandable_block(buffer, summary='s\n', expanded_text='b1\nb2\nb3\n', calls=calls, index=2, width=40)
    assert buffer.toggle_details() is True
    # Cache the oldest block first, so it is the LRU victim if a paint evicts mid-paint.
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=40)] == ['o1', 'o2', 'o3']
    assert calls == [0]

    view = TranscriptView(buffer)
    window = view.window(width=40, height=7)
    joins = view.joins()
    # Both visible blocks rendered once each: the rows()/continued() pair neither
    # evicted a block the same paint still needed nor re-rendered it.
    assert calls == [0, 2, 1]
    assert window == ['a1', 'a2', 'a3', 'b1', 'b2', 'b3', '']
    assert joins == (False,) * 8
    # Visible blocks are cache hits on later paints. Walking up still probes
    # item 0 once per paint, so the block trimmed after the first paint renders
    # once per following paint; the visible blocks never re-render.
    assert view.window(width=40, height=7) == window
    assert view.joins() == joins
    assert calls == [0, 2, 1, 0]
    assert _cached_rows(buffer) == 6


def test_nested_paint_reads_survive_the_outer_trim() -> None:
    buffer = TranscriptBuffer(max_lines=4, max_chars=10_000)
    calls: list[int] = []
    _expandable_block(buffer, summary='old\n', expanded_text='o1\no2\no3\n', calls=calls, index=0, width=40)
    _expandable_block(buffer, summary='s\n', expanded_text='a1\na2\na3\n', calls=calls, index=1, width=40)
    _expandable_block(buffer, summary='s\n', expanded_text='b1\nb2\nb3\n', calls=calls, index=2, width=40)
    assert buffer.toggle_details() is True
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=40)] == ['o1', 'o2', 'o3']
    assert calls == [0]

    view = TranscriptView(buffer)
    # The surface wraps the whole paint; `window()`/`joins()` nest inside it. Their
    # reads must survive the outer trim, or every following paint re-renders.
    for _ in range(2):
        with buffer.painting():
            window = view.window(width=40, height=7)
            joins = view.joins()
        assert window == ['a1', 'a2', 'a3', 'b1', 'b2', 'b3', '']
        assert joins == (False,) * 8
    # Nested reads survive the outer trim: all three blocks, including the one
    # the view only probes while walking up, stay cached across both paints.
    assert calls == [0, 2, 1]
    assert _cached_rows(buffer) == 9


def test_paint_keeps_an_oversized_visible_block_cached_across_paints() -> None:
    buffer = TranscriptBuffer(max_lines=4, max_chars=10_000)
    calls: list[int] = []
    _expandable_block(buffer, summary='old\n', expanded_text='o1\no2\no3\n', calls=calls, index=0, width=40)
    _expandable_block(
        buffer,
        summary='s\n',
        expanded_text='b1\nb2\nb3\nb4\nb5\nb6\n',
        calls=calls,
        index=1,
        width=40,
    )
    assert buffer.toggle_details() is True
    assert [Text.from_ansi(row).plain for row in buffer.rows(0, width=40)] == ['o1', 'o2', 'o3']
    assert calls == [0]

    view = TranscriptView(buffer)
    for _ in range(2):
        with buffer.painting():
            window = view.window(width=40, height=3)
            view.joins()
        assert window == ['b5', 'b6', '']
        assert calls == [0, 1]


def test_transcript_eviction_releases_an_evicted_blocks_cache() -> None:
    evict_buf = TranscriptBuffer(max_lines=2, max_chars=10_000)
    evicted = _block(evict_buf, width=40)
    evicted.write('old\n')
    assert [Text.from_ansi(row).plain for row in evict_buf.rows(0, width=40)] == ['old']
    evicted_ref = weakref.ref(evicted)
    evict_buf.write('line1\nline2\n')
    assert _cached_rows(evict_buf) == 0
    del evicted
    gc.collect()
    assert evicted_ref() is None


def test_part_ignores_an_id_the_buffer_no_longer_holds() -> None:
    buffer = TranscriptBuffer(max_lines=2, max_chars=10_000)
    for name in ('old', 'middle', 'newest'):
        block = _block(buffer)
        block.part = TextPart(content=name)
        block.write(f'{name}\n')
    assert buffer.ids().start > 0, 'the oldest answer was evicted'
    assert buffer.part(0) is None, 'an evicted id must not index a newer answer'
    assert buffer.part(buffer.end) is None


def test_rebind_restores_row_cache_budget_enforcement() -> None:
    rebind_buf = TranscriptBuffer(max_lines=4, max_chars=10_000)
    rebind_calls: list[int] = []
    _expandable_block(rebind_buf, summary='s0\n', expanded_text='a0\nb0\nc0\n', calls=rebind_calls, index=0)
    _expandable_block(rebind_buf, summary='s1\n', expanded_text='a1\nb1\nc1\n', calls=rebind_calls, index=1)
    _expandable_block(rebind_buf, summary='s2\n', expanded_text='a2\nb2\nc2\n', calls=rebind_calls, index=2)
    rebind_buf.write('plain\n')
    vars(rebind_buf).pop('_row_cache', None)
    vars(rebind_buf).pop('_cached_rows', None)
    TranscriptBuffer.rebind(rebind_buf)
    rebind_buf.toggle_details()
    for index in range(3):
        rebind_buf.rows(index, width=40)
    assert _cached_rows(rebind_buf) <= rebind_buf.max_lines


@pytest.mark.parametrize('budget', ['rows', 'items', 'paint'])
def test_every_eviction_releases_what_the_renderer_cached(budget: str) -> None:
    buffer = TranscriptBuffer(max_lines=5, max_chars=10_000)
    released: list[MarkdownBlock] = []
    first, second = _block(buffer, streaming=True), _block(buffer, streaming=True)
    first.write('a' * 10 + '\n')
    second.write('b\n')
    first.released = lambda: released.append(first)
    assert len(buffer.rows(0, width=2)) == 5
    if budget == 'rows':
        buffer.rows(1, width=2)
    elif budget == 'items':
        buffer.write('c\n' * 4)
    else:
        with buffer.painting():
            buffer.rows(1, width=2)
    assert released == [first]


def _echo(*, source: str, width: int) -> str:
    del width
    return source


def test_invalidate_never_evicts_the_block_it_charges() -> None:
    buffer = TranscriptBuffer(max_chars=100)
    buffer.write('old\n')
    block = buffer.markdown(render=_echo, width=80)
    block.extend('x' * 50)
    block.invalidate(extra_chars=99)
    assert block.chars <= buffer.max_chars
    assert 'x' * 50 in plain(buffer, width=60)


def test_rebind_recounts_retained_chars() -> None:
    buffer = TranscriptBuffer(max_chars=10)
    buffer.write('aaaa\nbbbb\n')
    buffer._chars = 0  # pyright: ignore[reportPrivateUsage]
    TranscriptBuffer.rebind(buffer)
    buffer.write('cccc\n')
    assert plain(buffer) == ['bbbb', 'cccc', '']


def test_markdown_stream_prune_keeps_escapes_whole() -> None:
    block = TranscriptBuffer(max_chars=4).markdown(render=_echo, width=80, streaming=True)
    block.write('abcdefgh\x1b[31mX')
    (row,) = block.rows(width=80)
    assert Text.from_ansi(row).plain == 'X'
    assert '\x1b[31m' in row


def test_line_rows_share_the_row_cache_budget() -> None:
    buffer = TranscriptBuffer(max_lines=10)
    buffer.write(('x' * 100 + '\n') * 10)
    for item in buffer.ids()[:-1]:
        assert len(buffer.rows(item, width=10)) == 10
    assert _cached_rows(buffer) == 10


def test_colon_sgr_keeps_the_streaming_line_visible() -> None:
    buffer = TranscriptBuffer()
    buffer.write('\x1b[4:3mcurly \x1b[38:2::255:0:0mred')
    assert plain(buffer) == ['curly red']


def test_ending_a_block_drops_its_lines_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    wrapped: list[str] = []
    real = prompt_transcript.wrap

    def counting(line: Text, *, width: int) -> tuple[str, ...]:
        wrapped.append(line.plain)
        return real(line, width=width)

    monkeypatch.setattr(prompt_transcript, 'wrap', counting)
    block = TranscriptBuffer().markdown(render=_echo, width=80, streaming=True)
    block.write('a\nb\n')
    block.rows(width=80)
    assert wrapped == ['a', 'b']
    block.drop_rows()
    block.rows(width=80)
    assert wrapped == ['a', 'b']
    block.end()
    block.rows(width=80)
    assert wrapped == ['a', 'b', 'a', 'b']


def test_recolor_translates_the_base_style() -> None:
    """Not a VCR test: `recolor` is local style translation with no model request."""
    text = Text('muted', style=Style(color=TOKYO_MUTED, bold=True))
    with theme.use(lambda: 'default', background='#000000'):
        style = recolor(text, source='tokyo_night', target='default').style
    assert isinstance(style, Style) and style.bold and style.color is not None
    assert style.color.name == theme.GREY.lower()
