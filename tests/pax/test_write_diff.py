"""Successful filesystem writes display their native proposed diff."""

import io
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text
from termflow.ansi.utils import visible_length

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness.coder import Coder
from pydantic_ai_pax import Session, StreamRenderer
from pydantic_ai_pax.ui.rendering import theme


@pytest.mark.parametrize('existing', [False, True])
async def test_write_diff_through_agent(tmp_path: Path, existing: bool) -> None:
    path = tmp_path / 'example.txt'
    if existing:
        path.write_text('old content\n')
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None, show_tool_output=True)
    calls = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {0: DeltaToolCall(name='write_file', json_args='{"path":"example.txt","content":"new content\\n"}')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=respond), capabilities=[Coder()])
    session = Session(agent, deps=None, workspace=tmp_path, on_stream_event=renderer.on_stream_event)
    await session.prompt('write the file')
    assert path.read_text() == 'new content\n'
    assert '+new content' in output.getvalue()
    assert output.getvalue().count('● write_file example.txt') == 1
    assert 'Wrote ' not in output.getvalue()
    assert ('-old content' in output.getvalue()) == existing


@pytest.mark.parametrize(('diff_blocks', 'widths'), [(False, [13, 13]), (True, [20, 20])])
async def test_diff_blocks_fill_edit_rows_to_the_console_width(
    tmp_path: Path, diff_blocks: bool, widths: list[int]
) -> None:
    """`display.diff_blocks` fills the removed and added rows the shell prints for an edit, in their colour."""
    path = tmp_path / 'example.txt'
    path.write_text('old content\n')
    output = io.StringIO()
    renderer = StreamRenderer(
        Console(file=output, force_terminal=True, color_system='truecolor', width=20),
        stop_loading=lambda: None,
        show_tool_output=True,
    )
    calls = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            args = '{"path":"example.txt","old_text":"old content","new_text":"new content"}'
            yield {0: DeltaToolCall(name='edit_file', json_args=args)}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=respond), capabilities=[Coder()])
    with theme.use(lambda: 'default', diff_blocks=lambda: diff_blocks):
        session = Session(agent, deps=None, workspace=tmp_path, on_stream_event=renderer.on_stream_event)
        await session.prompt('edit the file')
    assert path.read_text() == 'new content\n'
    rows = [row for row in output.getvalue().splitlines() if Text.from_ansi(row).plain.startswith(('+ ', '- '))]
    assert [visible_length(row) for row in rows] == widths
