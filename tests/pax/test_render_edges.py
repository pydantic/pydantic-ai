"""Malformed and unmatched tool events remain safe to display."""

import io
from dataclasses import dataclass

import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import (
    CapabilityEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
)
from pydantic_ai.messages import (
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileEditedEvent, FileWrittenEvent
from pydantic_ai_pax import StreamRenderer
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.compact_renderer import CompactStreamRenderer
from pydantic_ai_pax.ui.rendering.rendering import render_markdown
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text
from tests.conftest import no_leaked_tasks


@dataclass(kw_only=True)
class Notice(CapabilityEvent, namespace='test'):
    pass


@pytest.mark.parametrize('show_tool_output', [False, True])
async def test_render_edge_events(show_tool_output: bool) -> None:
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None, show_tool_output=show_tool_output)
    await renderer.on_stream_event(Notice())
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 123})))
    await renderer.on_stream_event(
        FunctionToolCallEvent(part=ToolCallPart('edit_file', {'path': 'file'}, tool_call_id='edit'))
    )
    await renderer.on_stream_event(
        FileEditedEvent(
            path='file', root_dir='/tmp', content_hash='hash', diff='diff', truncated=True, tool_call_id='edit'
        )
    )
    for tool in ('grep', 'shell'):
        await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart(tool, '{', tool_call_id=tool)))
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('read_file', {})))
    for content in (
        ToolReturnPart('grep', 'retry', tool_call_id='g', outcome='retried'),
        ToolReturnPart('grep', {}, tool_call_id='g'),
    ):
        await renderer.on_stream_event(
            FunctionToolCallEvent(part=ToolCallPart('grep', {'pattern': 'x'}, tool_call_id='g'))
        )
        await renderer.on_stream_event(FunctionToolResultEvent(part=content))
    # A retried call carries the error, not matches, so it gets the failure row instead of search results.
    assert output.getvalue().count('tool did not return text results') == (1 if show_tool_output else 0)
    assert "● grep 'x' in '.'\n  ⎿ retry\n\n" in output.getvalue()
    for operation in ('write', 'create_directory'):
        await renderer.on_stream_event(
            FileChangeRequestedEvent(
                path='file',
                root_dir='/tmp',
                operation='write' if operation == 'write' else 'create_directory',
                diff='',
                truncated=False,
                tool_call_id='write',
            )
        )
    await renderer.on_stream_event(
        FileWrittenEvent(path='file', root_dir='/tmp', content_hash='hash', tool_call_id='write')
    )
    await renderer.on_stream_event(FileWrittenEvent(path='other', root_dir='/tmp', content_hash='hash'))
    assert 'Wrote' not in output.getvalue()
    assert 'write_file' in output.getvalue()


@pytest.mark.parametrize('abort', [False, True])
@pytest.mark.parametrize('show_tool_output', [False, True])
async def test_refused_write_releases_diff(abort: bool, show_tool_output: bool) -> None:
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None, show_tool_output=show_tool_output)
    for call_id in ('refused', 'pending'):
        await renderer.on_stream_event(
            FileChangeRequestedEvent(
                path='file',
                root_dir='/tmp',
                operation='write',
                diff='sentinel proposed diff',
                truncated=False,
                tool_call_id=call_id,
            )
        )
    if abort:
        await renderer.abort()
    else:
        await renderer.on_stream_event(
            FunctionToolResultEvent(part=ToolReturnPart('write_file', 'refused', tool_call_id='refused'))
        )
    await renderer.on_stream_event(
        FileWrittenEvent(path='file', root_dir='/tmp', content_hash='hash', tool_call_id='refused')
    )
    assert 'sentinel proposed diff' not in output.getvalue()
    await renderer.on_stream_event(
        FileWrittenEvent(path='file', root_dir='/tmp', content_hash='hash', tool_call_id='pending')
    )
    assert ('sentinel proposed diff' in output.getvalue()) == (not abort)


async def test_thinking_deltas_and_abort() -> None:
    renderer = StreamRenderer(Console(file=io.StringIO(), force_terminal=True), stop_loading=lambda: None)
    await renderer.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('start')))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta=' more')))
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta='{}')))
    await renderer.abort()


async def test_a_part_follows_its_console_to_another_file() -> None:
    """The terminal showing another session hands its console a new file mid-part: the rest of the part goes there."""
    before, after = io.StringIO(), io.StringIO()
    console = Console(file=before, force_terminal=False)
    renderer = StreamRenderer(console, stop_loading=lambda: None)
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('shown before\nhalf a ')))
    console.file = after
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='line\n')))
    await renderer.finish()
    assert 'shown before' in before.getvalue() and 'half a' not in before.getvalue()
    assert 'half a line' in after.getvalue() and 'shown before' not in after.getvalue()


@pytest.mark.parametrize('renderer_cls', [StreamRenderer, CompactStreamRenderer])
async def test_a_partial_line_moves_to_the_new_surface_once(renderer_cls: type[StreamRenderer]) -> None:
    """The line still arriving leaves the old surface's source, and the new surface starts without a blank row."""
    before, after = (PromptSurface(output=io.StringIO(), size=lambda: (100, 30)) for _ in range(2))
    console = Console(file=before, force_terminal=True, color_system='truecolor', width=100)
    renderer = renderer_cls(console, stop_loading=lambda: None, smooth=False)
    await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('shown before\nhalf a ')))
    console.file = after
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='line')))
    await renderer.finish()
    old = '\n'.join(Text.from_ansi(row).plain for row in before.transcript.frame(width=60, height=30).rows)
    new = [Text.from_ansi(row).plain for row in after.transcript.frame(width=100, height=30).rows]
    assert 'shown before' in old and 'half a' not in old
    assert new[0] == 'half a line'


@pytest.mark.parametrize('terminal', [False, True])
@pytest.mark.parametrize('thinking', [False, True])
async def test_echo_prompt_resumes_active_part(thinking: bool, terminal: bool) -> None:
    """Steering drains pending Markdown, then keeps same-index deltas and later parts."""
    with no_leaked_tasks():
        output = io.StringIO()
        renderer = StreamRenderer(Console(file=output, force_terminal=terminal), stop_loading=lambda: None)
        part = ThinkingPart('before\nunfinished') if thinking else TextPart('before\nunfinished')
        await renderer.on_stream_event(PartStartEvent(index=7, part=part))
        await renderer.echo_prompt('[bold]steer[/bold]\x1b[2J\r\x00')
        echoed = Text.from_ansi(output.getvalue()).plain
        assert 'before' in echoed
        assert 'unfinished' in echoed
        assert '> [bold]steer[/bold]\\x1b[2J\\x0d\\x00' in echoed
        assert output.getvalue().endswith('\n\n')
        assert echoed.index('before') < echoed.index('unfinished') < echoed.index('> ')

        # A delta for another index must not enter the restarted pipeline.
        await renderer.on_stream_event(PartDeltaEvent(index=6, delta=TextPartDelta('wrong index')))
        delta = ThinkingPartDelta(content_delta='continued') if thinking else TextPartDelta('continued')
        await renderer.on_stream_event(PartDeltaEvent(index=7, delta=delta))
        await renderer.on_stream_event(PartEndEvent(index=7, part=part))
        await renderer.on_stream_event(PartDeltaEvent(index=7, delta=TextPartDelta('ended part')))
        await renderer.on_stream_event(PartStartEvent(index=8, part=TextPart('future')))
        await renderer.on_stream_event(PartDeltaEvent(index=8, delta=TextPartDelta(' delta')))
        await renderer.finish()
        rendered = Text.from_ansi(output.getvalue()).plain
        assert 'continued' in rendered
        assert 'future delta' in rendered
        assert rendered.index('> ') < rendered.index('continued') < rendered.index('future delta')
        assert 'wrong index' not in rendered
        assert 'ended part' not in rendered
        assert rendered.count('Thinking ') == (2 if thinking else 0)


@pytest.mark.parametrize('show_thinking', [False, True])
async def test_echo_prompt_without_active_part(show_thinking: bool) -> None:
    output = io.StringIO()
    renderer = StreamRenderer(
        Console(file=output), stop_loading=lambda: None, show_thinking=show_thinking, tool_calls='grouped'
    )
    if not show_thinking:
        await renderer.on_stream_event(PartStartEvent(index=0, part=ThinkingPart('hidden reasoning')))
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('read_file', {'path': 'file'})))
    await renderer.echo_prompt('steer')
    echoed = output.getvalue()
    assert 'read_file' in echoed
    assert echoed.endswith('> steer\n\n')
    await renderer.on_stream_event(PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta='hidden delta')))
    await renderer.on_stream_event(PartStartEvent(index=1, part=TextPart('answer')))
    await renderer.finish()
    assert 'answer' in output.getvalue()
    assert 'hidden' not in output.getvalue()
    assert 'Thinking' not in output.getvalue()


async def test_echo_prompt_idle_is_literal() -> None:
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None)
    await renderer.echo_prompt('[bold]first[/bold]\nsecond\tline\x07')
    await renderer.finish()
    assert output.getvalue() == '> [bold]first[/bold]\n  second  line\\x07\n\n'


async def test_echo_prompt_stands_apart_from_answers() -> None:
    """The echoed prompt has an accent marker and bold text, unlike the plain answer around it."""
    output = io.StringIO()
    # Fixed colours: otherwise Rich reads `COLORTERM` and `NO_COLOR`, and may downsample or drop the accent.
    console = Console(file=output, force_terminal=True, color_system='truecolor', no_color=False, width=80)
    renderer = StreamRenderer(console, stop_loading=lambda: None)
    await renderer.echo_prompt('first\nsecond')
    echoed = Text.from_ansi(output.getvalue())
    assert echoed.plain.rstrip('\n') == '> first\n  second'
    assert output.getvalue().endswith('\n\n')
    marker, first, second = (echoed.get_style_at_offset(Console(), offset) for offset in (0, 2, 10))
    assert marker.bold and marker.color is not None and marker.color.triplet is not None
    assert marker.color.triplet.hex == theme.LITHIUM.lower()
    assert first.bold and first.color is None
    assert second.bold
    assert marker.bgcolor is None and first.bgcolor is None, 'the default theme has no tint'


@pytest.mark.parametrize(
    ('name', 'tint'),
    [
        pytest.param('tokyo_night', '#2e303f', id='dark-palette-lightens'),
        pytest.param('github_light', '#f6f6f7', id='light-palette-darkens'),
    ],
)
async def test_echo_prompt_has_a_background_only_the_prompt_carries(
    name: str, tint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prompt's background, indented rows included, moves from the palette's towards its text; answers keep none."""
    monkeypatch.setenv('COLORTERM', 'truecolor')
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system='truecolor', no_color=False, width=80)
    with theme.use(lambda: name):
        renderer = StreamRenderer(console, stop_loading=lambda: None)
        await renderer.echo_prompt('first\nsecond')
        await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart('answer')))
        await renderer.finish()
    echoed = Text.from_ansi(output.getvalue())
    assert echoed.plain.startswith('> first\n  second\n\nanswer')
    marker, first, indent, second, answer = (
        echoed.get_style_at_offset(Console(), offset) for offset in (0, 2, 8, 10, echoed.plain.index('answer'))
    )
    for style in (marker, first, indent, second):
        assert style.bgcolor is not None and style.bgcolor.triplet is not None
        assert style.bgcolor.triplet.hex == tint.lower()
    assert first.bold and second.bold
    assert answer.bgcolor is None


async def test_echo_prompt_has_no_tint_without_truecolor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rounded to 256 colours, `tokyo_night`'s tint would be teal, so the prompt keeps the bold text alone."""
    monkeypatch.setenv('COLORTERM', '')
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system='256', no_color=False, width=80)
    with theme.use(lambda: 'tokyo_night'):
        renderer = StreamRenderer(console, stop_loading=lambda: None)
        await renderer.echo_prompt('first')
        await renderer.finish()
    echoed = Text.from_ansi(output.getvalue())
    marker, first = (echoed.get_style_at_offset(Console(), offset) for offset in (0, 2))
    assert marker.bgcolor is None and first.bgcolor is None
    assert first.bold


async def test_echo_prompt_wraps_under_its_text_at_every_width() -> None:
    """Wrapped rows start under the text, not under the marker, also once the terminal is resized."""
    surface = PromptSurface(output=io.StringIO(), size=lambda: (24, 24))
    renderer = StreamRenderer(Console(file=surface, force_terminal=True, width=24), stop_loading=lambda: None)
    await renderer.echo_prompt('read src/parser/parser.rs and fix the bug')

    def rows(width: int) -> list[str]:
        items = surface.transcript.ids()
        return [Text.from_ansi(row).plain for item in items for row in surface.transcript.rows(item, width=width)]

    assert rows(24)[:4] == ['> read', '  src/parser/parser.rs', '  and fix the bug', '']
    assert rows(40)[:3] == ['> read src/parser/parser.rs and fix the', '  bug', '']


@pytest.mark.parametrize('surface_output', [False, True])
@pytest.mark.parametrize('thinking', [False, True])
@pytest.mark.parametrize('pending_line', [False, True])
@pytest.mark.parametrize('remainder', ['print(2)\n```\nAfter\n', '```\nAfter\n', ''])
async def test_echo_prompt_preserves_fence(
    surface_output: bool, thinking: bool, pending_line: bool, remainder: str
) -> None:
    """Continued fences keep their language, including when replayed at a new width."""
    output = io.StringIO()
    surface = PromptSurface(output=output, size=lambda: (60, 24)) if surface_output else None
    renderer = StreamRenderer(Console(file=surface or output, force_terminal=True, width=60), stop_loading=lambda: None)
    source = '```python\nprint(1)' + ('' if pending_line else '\n')
    part = ThinkingPart(source) if thinking else TextPart(source)
    await renderer.on_stream_event(PartStartEvent(index=7, part=part))
    await renderer.echo_prompt('steer')
    delta = ThinkingPartDelta(content_delta=remainder) if thinking else TextPartDelta(remainder)
    await renderer.on_stream_event(PartDeltaEvent(index=7, delta=delta))
    await renderer.on_stream_event(PartEndEvent(index=7, part=part))
    await renderer.finish()
    for width in (60, 45, 70, 45):
        rendered = Text.from_ansi(
            '\n'.join(row for item in surface.transcript.ids() for row in surface.transcript.rows(item, width=width))
            if surface
            else output.getvalue()
        ).plain
        assert rendered.count('python ') == (2 if 'print(2)' in remainder else 1)
        assert rendered.count('print(1)') == 1
        assert 'text ' not in rendered
        assert '```' not in rendered
        assert rendered.index('print(1)') < rendered.index('> steer')
        if 'print(2)' in remainder:
            assert rendered.count('print(2)') == 1
            assert rendered.index('> steer') < rendered.index('print(2)') < rendered.index('After')
        elif 'After' in remainder:
            assert rendered.index('> steer') < rendered.index('After')


@pytest.mark.parametrize('surface_output', [False, True])
@pytest.mark.parametrize('thinking', [False, True])
async def test_echo_prompt_preserves_list_numbering(surface_output: bool, thinking: bool) -> None:
    """Repeated steering preserves automatic numbering in the stream and resize replay."""
    output = io.StringIO()
    surface = PromptSurface(output=output, size=lambda: (60, 24)) if surface_output else None
    renderer = StreamRenderer(Console(file=surface or output, force_terminal=True, width=60), stop_loading=lambda: None)
    part = ThinkingPart('1. first\n') if thinking else TextPart('1. first\n')
    await renderer.on_stream_event(PartStartEvent(index=7, part=part))
    for text in ('second', 'third'):
        await renderer.echo_prompt(f'before {text}')
        content = f'1. {text}\n'
        delta = ThinkingPartDelta(content_delta=content) if thinking else TextPartDelta(content)
        await renderer.on_stream_event(PartDeltaEvent(index=7, delta=delta))
    await renderer.finish()
    for width in (60, 45, 70, 45):
        rendered = Text.from_ansi(
            '\n'.join(row for item in surface.transcript.ids() for row in surface.transcript.rows(item, width=width))
            if surface
            else output.getvalue()
        ).plain
        assert rendered.count('1. first') == 1
        assert rendered.count('2. second') == 1
        assert rendered.count('3. third') == 1
        assert rendered.index('1. first') < rendered.index('> before second') < rendered.index('2. second')
        assert rendered.index('2. second') < rendered.index('> before third') < rendered.index('3. third')


# Joined emoji, Persian with a non-joiner, and Hebrew and Arabic with direction marks show as written. The bidi
# override and isolate that could reorder a span, and a real control, stay escaped.
_JOINED = '👨\u200d👩\u200d👧 می\u200cخواهم \u200eשלום\u200f! \u061cمرحبا'
_HOSTILE = '\u202eevil\u202c \u2066x\u2069 \x07'
_HOSTILE_ESCAPED = '\\u202eevil\\u202c \\u2066x\\u2069 \\x07'


def test_an_escape_reads_the_same_at_any_width() -> None:
    r"""A code point above U+00FF is escaped at its full width, so U+202E can't read as `\x20` and the text `2e`."""
    assert terminal_text('\x07\u202e\U000e0001') == '\\x07\\u202e\\U000e0001'


@pytest.mark.parametrize('path', ['streamed answer', 'replayed answer'])
async def test_code_in_an_answer_still_escapes_joiners_and_direction_marks(path: str) -> None:
    """A mark hidden in a command or link the user may copy stays visible in code and links; prose around it keeps it.

    Not a VCR test: rendering text is local and sends no model request.
    """
    text = (
        'Run `rm\u200f -r` or:\n\n```bash\nrm -rf ./build\u200f/cache\n```\n\n'
        'See https://example.com/a\u200f/b and [👨\u200d👩\u200d👧 docs](https://example.com/c\u200c/d), then say \u200eשלום\n'
    )
    if path == 'streamed answer':
        output = io.StringIO()
        renderer = StreamRenderer(Console(file=output, width=200), stop_loading=lambda: None)
        await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart(text)))
        await renderer.finish()
        raw = output.getvalue()
    else:
        raw = render_markdown(source=text, width=200, thinking=False, colors=None)
    shown = Text.from_ansi(raw).plain
    assert 'rm\\u200f -r' in shown
    assert './build\\u200f/cache' in shown
    assert 'https://example.com/a\\u200f/b' in shown
    assert '\u200eשלום' in shown
    assert '👨\u200d👩\u200d👧 docs' in shown, 'a link label is prose'
    assert '\u200f' not in raw, 'no mark reaches the screen or a link target'
    assert '\u200c' not in raw


@pytest.mark.parametrize('path', ['streamed answer', 'replayed answer', 'echoed prompt'])
async def test_prose_keeps_joiners_and_direction_marks_but_escapes_overrides(path: str) -> None:
    """Not a VCR test: rendering text is local and sends no model request."""
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output, width=200), stop_loading=lambda: None)
    text = f'{_JOINED} {_HOSTILE}'
    if path == 'streamed answer':
        await renderer.on_stream_event(PartStartEvent(index=0, part=TextPart(text)))
        await renderer.finish()
        shown = output.getvalue()
    elif path == 'replayed answer':
        shown = render_markdown(source=text, width=200, thinking=False, colors=None)
    else:
        await renderer.echo_prompt(text)
        await renderer.finish()
        shown = output.getvalue()
    assert f'{_JOINED} {_HOSTILE_ESCAPED}' in shown


async def test_tool_arguments_still_escape_joiners_and_direction_marks() -> None:
    """Outside prose, a joiner or mark hidden in a tool call's command stays visible as an escape.

    Not a VCR test: rendering a tool call is local and sends no model request.
    """
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output, width=200), stop_loading=lambda: None)
    await renderer.on_stream_event(FunctionToolCallEvent(part=ToolCallPart('shell', {'command': 'a\u200cb\u200fc'})))
    await renderer.finish()
    shown = output.getvalue()
    assert 'a\\u200cb\\u200fc' in shown
    assert '\u200c' not in shown and '\u200f' not in shown
