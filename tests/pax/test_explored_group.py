"""Consecutive context-gathering calls collapse into one `● Explored …` line in the live prompt, and Ctrl+O lists them."""

import io

from rich.console import Console
from rich.text import Text

from pydantic_ai import FunctionToolCallEvent, FunctionToolResultEvent, PartStartEvent, TextPart
from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from pydantic_ai_harness.file_system import FileEditedEvent
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandStartedEvent
from pydantic_ai_pax import StreamRenderer
from pydantic_ai_pax.runtime.sandbox_calls import SandboxCallStartedEvent
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface


def call(name: str, index: int = 0, **args: object) -> FunctionToolCallEvent:
    return FunctionToolCallEvent(part=ToolCallPart(name, args, tool_call_id=f'{name}-{index}'))


def live(*, width: int = 80, show_tool_output: bool = False) -> tuple[PromptSurface, StreamRenderer]:
    surface = PromptSurface(output=io.StringIO(), size=lambda: (width, 24))
    console = Console(file=surface, force_terminal=True, width=width)
    return surface, StreamRenderer(console, stop_loading=lambda: None, show_tool_output=show_tool_output)


def rows(surface: PromptSurface, *, width: int = 80) -> list[str]:
    frame = [Text.from_ansi(row).plain for row in surface.transcript.frame(width=width, height=50).rows]
    while frame and not frame[-1]:
        frame.pop()
    return frame


async def gather(renderer: StreamRenderer, start: int = 0) -> None:
    await renderer.on_stream_event(call('grep', start, pattern='SandboxCallOrder'))
    await renderer.on_stream_event(call('read_file', start + 1, path='sandbox_calls.py'))
    await renderer.on_stream_event(call('list_files', start + 2, path='tests/pax', glob='*.py'))
    await renderer.on_stream_event(call('read_file', start + 3, path='rendering.py', offset=400, limit=30))


async def test_consecutive_gathering_calls_share_one_line_that_ctrl_o_expands() -> None:
    surface, renderer = live()
    await gather(renderer)
    await renderer.finish()
    assert rows(surface) == ['● Explored 1 search, 2 files, 1 listing · ctrl+o to expand']
    surface.transcript.toggle_details()
    assert rows(surface) == [
        '● Explored 1 search, 2 files, 1 listing',
        "  ⎿ grep 'SandboxCallOrder' in '.'",
        '    read_file sandbox_calls.py',
        '    list_files tests/pax *.py',
        '    read_file rendering.py lines 400-429',
    ]


async def test_the_line_grows_in_place_while_calls_arrive() -> None:
    surface, renderer = live()
    await renderer.on_stream_event(call('read_file', 0, path='a.py'))
    assert rows(surface) == ['● Explored 1 file · ctrl+o to expand']
    await renderer.on_stream_event(call('read_file', 1, path='b.py'))
    await renderer.on_stream_event(
        FunctionToolResultEvent(part=ToolReturnPart('read_file', 'ok', tool_call_id='read_file-1'))
    )
    await renderer.on_stream_event(call('find_files', 2, pattern='*.py'))
    assert rows(surface) == ['● Explored 2 files, 1 search · ctrl+o to expand']


async def test_writes_edits_and_shell_keep_their_lines_and_end_the_group() -> None:
    surface, renderer = live()
    await gather(renderer)
    await renderer.on_stream_event(call('edit_file', 4, path='a.py'))
    await renderer.on_stream_event(
        FileEditedEvent(
            path='a.py',
            root_dir='/tmp',
            content_hash='h',
            diff='-old\n+new',
            truncated=False,
            tool_call_id='edit_file-4',
        )
    )
    await renderer.on_stream_event(call('read_file', 5, path='a.py'))
    await renderer.on_stream_event(call('shell', 6, command='pytest'))
    await renderer.on_stream_event(CommandStartedEvent(tool_call_id='shell-6', command='pytest', pid=1))
    await renderer.on_stream_event(
        CommandFinishedEvent(
            tool_call_id='shell-6',
            exit_code=0,
            pid=1,
            output_path='/o',
            status_path='/s',
            line_count=0,
            truncated=False,
        )
    )
    await renderer.on_stream_event(call('grep', 7, pattern='x', path='src'))
    await renderer.on_stream_event(call('write_file', 8, path='b.py'))
    await renderer.finish()
    assert rows(surface) == [
        '● Explored 1 search, 2 files, 1 listing · ctrl+o to expand',
        '',
        '● edit_file a.py',
        '',
        '- old',
        '+ new',
        '',
        '● Explored 1 file · ctrl+o to expand',
        '',
        '● shell pytest',
        '  ⎿ exit 0',
        '',
        '● Explored 1 search · ctrl+o to expand',
        '',
        '● write_file b.py',
    ]


async def test_text_ends_the_group() -> None:
    surface, renderer = live()
    await renderer.on_stream_event(call('read_file', 0, path='a.py'))
    await renderer.on_stream_event(PartStartEvent(index=1, part=TextPart(content='Found it.\n')))
    await renderer.on_stream_event(call('read_file', 2, path='b.py'))
    await renderer.finish()
    assert rows(surface) == [
        '● Explored 1 file · ctrl+o to expand',
        '',
        'Found it.',
        '',
        '● Explored 1 file · ctrl+o to expand',
    ]


async def test_sandbox_calls_group_without_an_empty_run_code_header() -> None:
    surface, renderer = live()
    for index, path in enumerate(['a.py', 'b.py']):
        part = ToolCallPart('read_file', {'path': path}, tool_call_id=f'code__{index}')
        await renderer.on_stream_event(SandboxCallStartedEvent(call=part))
    code = ToolCallPart('run_code', {'code': 'await read_file(path="a.py")'}, tool_call_id='code')
    await renderer.on_stream_event(FunctionToolCallEvent(code))
    await renderer.finish()
    assert rows(surface) == ['● Explored 2 files · ctrl+o to expand']


async def test_a_failed_call_ends_the_group_with_a_row_naming_it() -> None:
    surface, renderer = live()
    await renderer.on_stream_event(call('read_file', 0, path='a.py'))
    await renderer.on_stream_event(call('read_file', 1, path='nope.py'))
    failed = ToolReturnPart('read_file', 'File not found: nope.py', tool_call_id='read_file-1', outcome='failed')
    await renderer.on_stream_event(FunctionToolResultEvent(part=failed))
    await renderer.on_stream_event(call('grep', 2, pattern='x'))
    await renderer.finish()
    assert rows(surface) == [
        '● Explored 2 files · ctrl+o to expand',
        '',
        '  ⎿ File not found: nope.py · read_file nope.py',
        '',
        '● Explored 1 search · ctrl+o to expand',
    ]


async def test_arguments_that_do_not_validate_are_listed_as_given() -> None:
    surface, renderer = live()
    await renderer.on_stream_event(call('read_file', 0, file='a.py'))
    await renderer.on_stream_event(call('list_files', 1, limit='all'))
    await renderer.on_stream_event(call('glob'))
    await renderer.finish()
    surface.transcript.toggle_details()
    assert rows(surface) == [
        '● Explored 1 file, 1 listing, 1 search',
        '  ⎿ read_file file="a.py"',
        '    list_files limit="all"',
        '    glob',
    ]


async def test_a_narrow_terminal_drops_the_hint_before_the_summary() -> None:
    surface, renderer = live(width=30)
    await gather(renderer)
    await renderer.finish()
    assert rows(surface, width=30) == ['● Explored 1 search, 2 files,…']


async def test_shown_grep_results_keep_their_header() -> None:
    surface, renderer = live(show_tool_output=True)
    await renderer.on_stream_event(call('read_file', 0, path='a.py'))
    await renderer.on_stream_event(call('grep', 1, pattern='x'))
    await renderer.finish()
    assert rows(surface) == ['● Explored 1 file · ctrl+o to expand', '', "● grep 'x' in '.'"]


async def test_a_new_surface_starts_a_new_group() -> None:
    surface, renderer = live()
    await renderer.on_stream_event(call('read_file', 0, path='a.py'))
    other = PromptSurface(output=io.StringIO(), size=lambda: (80, 24))
    renderer.console.file = other
    await renderer.on_stream_event(call('read_file', 1, path='b.py'))
    await renderer.finish()
    assert rows(surface) == ['● Explored 1 file · ctrl+o to expand']
    assert rows(other) == ['● Explored 1 file · ctrl+o to expand']


async def test_output_that_cannot_expand_keeps_a_header_per_call() -> None:
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output, width=80), stop_loading=lambda: None)
    await renderer.on_stream_event(call('read_file', 0, path='a.py'))
    await renderer.on_stream_event(call('grep', 1, pattern='x'))
    await renderer.finish()
    assert output.getvalue() == "● read_file a.py\n\n● grep 'x' in '.'\n\n"
