"""Write diffs reach the terminal through the real tool event stream."""

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileSystem
from pydantic_ai_pax import Session, StreamRenderer
from pydantic_ai_pax.runtime.write_diffs import WRITE_DIFF, WriteDiffs, stamped_history


def write_model(content: str) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'done'
        else:
            yield {0: DeltaToolCall(name='write_file', json_args=json.dumps({'path': 'file.txt', 'content': content}))}

    return FunctionModel(stream_function=stream)


@pytest.mark.parametrize(
    ('old', 'content'),
    [
        pytest.param(None, 'new\n', id='create'),
        pytest.param('old\n', 'new\n', id='overwrite'),
        pytest.param('', 'new\n', id='overwrite-empty'),
        pytest.param('old\n', '', id='empty-file'),
        pytest.param('same\n', 'same\n', id='unchanged'),
        pytest.param(None, '', id='create-empty'),
        pytest.param('old', 'new', id='no-final-newline'),
        pytest.param('café\n', 'tea\n', id='unicode'),
        pytest.param(None, '\x1b[31mnew\n', id='terminal-controls'),
    ],
)
@pytest.mark.parametrize('show_tool_output', [False, True])
@pytest.mark.parametrize('terminal', [False, True])
async def test_write_file_renders_diff(
    tmp_path: Path, old: str | None, content: str, show_tool_output: bool, terminal: bool
) -> None:
    path = tmp_path / 'file.txt'
    if old is not None:
        path.write_text(old, encoding='utf-8')
    output = io.StringIO()
    renderer = StreamRenderer(
        Console(file=output, width=100, force_terminal=terminal),
        stop_loading=lambda: None,
        show_tool_output=show_tool_output,
    )
    session = Session(
        Agent(write_model(content), capabilities=[FileSystem()]),
        deps=None,
        workspace=tmp_path,
        on_stream_event=renderer.on_stream_event,
    )
    await session.prompt('write the file')
    await renderer.finish()

    assert path.read_text(encoding='utf-8') == content
    rendered = Text.from_ansi(output.getvalue()).plain
    assert rendered.count('● write_file file.txt') == 1
    assert 'Diff truncated.' not in rendered
    if (old or '') == content:
        assert rendered.split() == ['●', 'write_file', 'file.txt', 'done']
    else:
        # Termflow adds a space after the marker; redirected output uses the raw unified diff.
        separator = ' ' if terminal else ''
        for marker, text in (('-', old or ''), ('+', content)):
            for line in text.splitlines():
                safe_line = line.replace('\x1b', r'\x1b')
                assert f'{marker}{separator}{safe_line}' in rendered
        if not terminal and (old and not old.endswith('\n') or content and not content.endswith('\n')):
            assert r'\ No newline at end of file' in rendered


@pytest.mark.parametrize('conflict', [False, True])
async def test_unsuccessful_write_does_not_render_diff(tmp_path: Path, conflict: bool) -> None:
    path = tmp_path / 'file.txt'
    path.write_text('old\n')
    agent = Agent(write_model('new\n'), capabilities=[FileSystem()])

    @agent.on_event(FileChangeRequestedEvent)
    async def refuse(ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        if conflict:
            await anyio.to_thread.run_sync(path.write_text, 'external\n')
        else:
            event.cancel('not approved')

    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None)
    session = Session(agent, deps=None, workspace=tmp_path, on_stream_event=renderer.on_stream_event)
    await session.prompt('write the file')
    await renderer.finish()

    assert path.read_text() == ('external\n' if conflict else 'old\n')
    # A conflict fails the call; a cancelled write reports its own reason.
    if conflict:
        assert output.getvalue().startswith("● write_file file.txt\n  ⎿ Conflict: file 'file.txt' has changed")
        assert output.getvalue().endswith('\n\ndone\n\n')
        assert 'old' not in output.getvalue() and 'new' not in output.getvalue()
    else:
        assert output.getvalue() == '● write_file file.txt\n  ⎿ refused: not approved\n\ndone\n\n'


async def test_a_refused_edit_is_marked(tmp_path: Path) -> None:
    path = tmp_path / 'file.txt'
    path.write_text('old\n')
    edit = json.dumps({'path': 'file.txt', 'old_text': 'old', 'new_text': 'new'})

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'done'
        else:
            yield {0: DeltaToolCall(name='edit_file', json_args=edit)}

    agent = Agent(FunctionModel(stream_function=stream), capabilities=[FileSystem()])

    @agent.on_event(FileChangeRequestedEvent)
    async def refuse(ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        event.cancel('Protected file.\nAsk the owner first.')

    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None)
    session = Session(agent, deps=None, workspace=tmp_path, on_stream_event=renderer.on_stream_event)
    await session.prompt('edit the file')
    await renderer.finish()

    assert path.read_text() == 'old\n'
    assert output.getvalue() == '● edit_file file.txt\n  ⎿ refused: Protected file.\n\ndone\n\n'
    assert 'old' not in output.getvalue() and 'new' not in output.getvalue()


async def test_write_file_shows_truncation_in_compact_mode(tmp_path: Path) -> None:
    content = ''.join(f'line {index}\n' for index in range(2000))
    output = io.StringIO()
    renderer = StreamRenderer(Console(file=output), stop_loading=lambda: None)
    session = Session(
        Agent(write_model(content), capabilities=[FileSystem()]),
        deps=None,
        workspace=tmp_path,
        on_stream_event=renderer.on_stream_event,
    )
    await session.prompt('write the file')
    await renderer.finish()

    assert (tmp_path / 'file.txt').read_text() == content
    assert '+line 0\n' in output.getvalue()
    assert '+line 1999\n' not in output.getvalue()
    assert output.getvalue().count('Diff truncated.') == 1


async def test_unbound_write_diffs_commit_accepted_and_drop_cancelled(tmp_path: Path) -> None:
    """An unbound recorder commits the accepted write, drops the cancelled one, and stamps only the live copy."""
    (tmp_path / 'kept.py').write_text('b\n', encoding='utf-8')
    (tmp_path / 'refused.py').write_text('b\n', encoding='utf-8')

    async def probe(msgs: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if any(isinstance(part, ToolReturnPart) for message in msgs for part in message.parts):
            yield 'done'
        else:
            yield DeltaToolCalls(
                {
                    0: DeltaToolCall(
                        name='write_file',
                        json_args=json.dumps({'path': 'kept.py', 'content': 'z\n'}),
                        tool_call_id='w1',
                    ),
                    1: DeltaToolCall(
                        name='write_file',
                        json_args=json.dumps({'path': 'refused.py', 'content': 'z\n'}),
                        tool_call_id='w2',
                    ),
                }
            )

    bare = WriteDiffs()
    agent = Agent(
        FunctionModel(stream_function=probe),
        deps_type=type(None),
        capabilities=[FileSystem(root_dir=tmp_path), bare],
    )

    @agent.on_event(FileChangeRequestedEvent)
    async def refuse_second(ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        if event.path == 'refused.py':
            event.cancel('not approved')

    result = await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))
    assert (tmp_path / 'kept.py').read_text(encoding='utf-8') == 'z\n'
    assert (tmp_path / 'refused.py').read_text(encoding='utf-8') == 'b\n'
    messages = list(result.all_messages())
    bare.commit(messages)
    entries = bare.committed_entries()
    assert entries == {'w1': ('kept.py', '--- a/kept.py\n+++ b/kept.py\n@@ -1 +1 @@\n-b\n+z', False)}
    bare.sync_store()  # unbound: no-op
    assert bare.load_store() == entries
    stamped = stamped_history(messages, entries)
    parts = {
        part.tool_call_id: part for message in stamped for part in message.parts if isinstance(part, ToolReturnPart)
    }
    kept_metadata = parts['w1'].metadata
    assert isinstance(kept_metadata, dict) and WRITE_DIFF in kept_metadata
    refused_metadata = parts['w2'].metadata
    assert refused_metadata is None or WRITE_DIFF not in refused_metadata
    bare.unstamp(stamped)
    kept_after = parts['w1'].metadata
    assert kept_after is None or WRITE_DIFF not in kept_after
