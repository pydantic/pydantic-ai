"""A sample of each `display.transcript` style for the `/set` choice picker."""

from io import StringIO

from rich.console import Console

from pydantic_ai import FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart, ToolReturnPart
from pydantic_ai_harness.file_system import FileEditedEvent
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandStartedEvent
from pydantic_ai_pax.ui.rendering.compact_transcript import CompactTranscript
from pydantic_ai_pax.ui.rendering.explored_group import call_source, explored_ansi
from pydantic_ai_pax.ui.rendering.rendering import render_markdown
from pydantic_ai_pax.ui.rendering.tool_output import print_diff, print_tool_header


def transcript_preview(style: str, *, width: int) -> str:
    """Render the same multi-step turn in `full` or `compact` layout for the `/set` choice picker."""
    output = StringIO()
    console = Console(file=output, width=width, force_terminal=True, color_system='truecolor', highlight=False)
    if style == 'compact':
        ticks = iter((0.0, 4.0))
        compact = CompactTranscript(
            console,
            measure_thinking=True,
            clock=lambda: next(ticks),
            render_markdown=render_markdown,
        )
        compact.start_thinking('Checking the test failure in app.py.')
        compact.end_thinking()
        compact.add_note('Checking `src/app.py` and `src/util.py`.')
        for index, path in enumerate(('src/app.py', 'src/util.py')):
            call_id = f'read-{index}'
            compact.add_tool_call(
                FunctionToolCallEvent(ToolCallPart('read_file', {'path': path}, tool_call_id=call_id))
            )
            compact.add_tool_result(FunctionToolResultEvent(ToolReturnPart('read_file', 'ok', tool_call_id=call_id)))
        compact.add_tool_call(
            FunctionToolCallEvent(ToolCallPart('edit_file', {'path': 'src/app.py'}, tool_call_id='edit-1'))
        )
        compact.handle_capability(
            FileEditedEvent(
                path='src/app.py',
                root_dir='/tmp',
                content_hash='h',
                diff='-old\n+new',
                truncated=False,
                tool_call_id='edit-1',
            )
        )
        compact.add_tool_result(FunctionToolResultEvent(ToolReturnPart('edit_file', 'ok', tool_call_id='edit-1')))
        for index, command in enumerate(('pytest -q', 'ruff check')):
            call_id = f'shell-{index}'
            compact.add_tool_call(
                FunctionToolCallEvent(ToolCallPart('shell', {'command': command}, tool_call_id=call_id))
            )
            compact.handle_capability(CommandStartedEvent(tool_call_id=call_id, command=command, pid=index + 1))
            compact.handle_capability(
                CommandFinishedEvent(
                    tool_call_id=call_id,
                    exit_code=0,
                    pid=index + 1,
                    output_path='/tmp/out',
                    status_path='/tmp/status',
                    line_count=12,
                    truncated=False,
                )
            )
            compact.add_tool_result(FunctionToolResultEvent(ToolReturnPart('shell', 'ok', tool_call_id=call_id)))
        compact.close(trailing_blank=True)
        output.write(
            render_markdown(source='Fixed the check and tests pass.', width=width, thinking=False, colors='truecolor')
        )
        return output.getvalue().rstrip('\n')

    output.write(
        render_markdown(source='Checking the test failure in app.py.', width=width, thinking=True, colors='truecolor')
    )
    output.write('\n')
    output.write(
        render_markdown(
            source='Checking `src/app.py` and `src/util.py`.', width=width, thinking=False, colors='truecolor'
        )
    )
    output.write('\n')
    explored = call_source('read_file', 'src/app.py') + call_source('read_file', 'src/util.py') + '\n'
    output.write(explored_ansi(source=explored, width=width, colors='truecolor', expanded=False))
    print_tool_header(console, name='edit_file', argument='src/app.py')
    print_diff(console, '-old\n+new', truncated=False)
    console.print()
    print_tool_header(console, name='shell', argument='pytest -q')
    output.write(
        render_markdown(source='Fixed the check and tests pass.', width=width, thinking=False, colors='truecolor')
    )
    return output.getvalue().rstrip('\n')
