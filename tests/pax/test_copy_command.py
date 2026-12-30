"""`/copy`: the Markdown source of the latest responses, on the clipboard through `copy_text`.

Not VCR tests: they drive local `FunctionModel` turns and the command directly, with no provider request.
"""

import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import IO

import pytest
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from termflow.ansi import make_clipboard_copy

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaThinkingCalls, DeltaThinkingPart, FunctionModel
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime import session_runtime
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.copy_response import response_texts, run_copy_command
from pydantic_ai_pax.ui.prompt import text_clipboard
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.prompt.text_clipboard import ClipboardCommand

HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('first')]),
    ModelResponse(parts=[TextPart('# Older\n\n- one')]),
    ModelRequest(parts=[UserPromptPart('second')]),
    ModelResponse(
        parts=[
            ThinkingPart('private reasoning'),
            TextPart('Let me **check**.'),
            ToolCallPart('read', {'path': 'a.py'}, tool_call_id='1'),
        ]
    ),
    ModelRequest(parts=[ToolReturnPart('read', 'contents', tool_call_id='1')]),
    ModelResponse(parts=[ThinkingPart('more reasoning'), TextPart('Done: `a.py` is fine.')]),
    ModelRequest(parts=[ToolReturnPart('final_result', 'ok', tool_call_id='2')]),
    ModelResponse(parts=[ToolCallPart('read', {'path': 'b.py'}, tool_call_id='3'), TextPart('  \n')]),
    ModelRequest(parts=[ToolReturnPart('read', 'more', tool_call_id='3')]),
    ModelResponse(parts=[ThinkingPart('only thinking'), ToolCallPart('read', {'path': 'c.py'}, tool_call_id='4')]),
]


def copied(args: list[str], messages: list[ModelMessage] = HISTORY) -> tuple[str, list[str]]:
    clipboard: list[str] = []

    def copy(text: str) -> bool:
        clipboard.append(text)
        return True

    return run_copy_command(args, messages=messages, copy=copy), clipboard


class _Terminal(io.StringIO):
    """Output that says it is a terminal, as the one Pax runs in does."""

    def isatty(self) -> bool:
        return True


def test_copies_the_latest_response_with_text_without_thinking_or_tool_calls() -> None:
    assert response_texts(HISTORY) == ['Done: `a.py` is fine.', 'Let me **check**.', '# Older\n\n- one']
    assert copied([]) == ('Copied the last response (21 characters).', ['Done: `a.py` is fine.'])


def test_copies_control_characters_escaped_and_other_text_as_it_is() -> None:
    reply, clipboard = copied([], [ModelResponse(parts=[TextPart('run `ls`\x1b[201~\r\n\u202eabc')])])
    assert clipboard == ['run `ls`\\x1b[201~\\x0d\n\\u202eabc']
    assert reply == 'Copied the last response (31 characters).'
    prose = '100\u00a0%\u3000\u202fdone\tnow\u200d'
    assert copied([], [ModelResponse(parts=[TextPart(prose)])])[1] == [prose]


def test_copies_the_nth_latest_response() -> None:
    assert copied(['3']) == ('Copied response 3 from the end (14 characters).', ['# Older\n\n- one'])
    assert copied(['4']) == ('There are only 3 responses to copy.', [])
    assert copied(['2'], HISTORY[:2]) == ('There is only 1 response to copy.', [])
    assert copied([], [ModelResponse(parts=[TextPart('x')])]) == ('Copied the last response (1 character).', ['x'])


def test_empty_conversation_copies_nothing() -> None:
    assert copied([], []) == ('No response to copy yet.', [])
    assert copied([], [ModelRequest(parts=[UserPromptPart('hi')])]) == ('No response to copy yet.', [])


def test_says_so_when_nothing_could_take_the_text() -> None:
    reply = run_copy_command(['2'], messages=HISTORY, copy=lambda text: False)
    assert reply == (
        "Couldn't copy response 2 from the end: "
        'Pax found no clipboard command here, and no terminal to ask to copy over OSC 52.'
    )


@pytest.mark.parametrize('args', [['0'], ['-1'], ['two'], ['1', '2']])
def test_rejects_anything_but_a_positive_count(args: list[str]) -> None:
    with pytest.raises(ValueError, match=r'Usage: /copy \[N\]'):
        copied(args)


async def test_shell_copies_the_last_completed_response_even_mid_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clipboard: list[tuple[str, IO[str]]] = []

    def copy_text(text: str, *, output: IO[str]) -> None:
        clipboard.append((text, output))

    monkeypatch.setattr(session_runtime, 'copy_text', copy_text)
    monkeypatch.delenv('SSH_CONNECTION', raising=False)
    monkeypatch.delenv('SSH_TTY', raising=False)
    # A local clipboard command copies whatever Pax's output is.
    monkeypatch.setattr(text_clipboard, 'copy_command', lambda: ClipboardCommand(argv=('/bin/pbcopy',)))
    replies: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaThinkingCalls]:
        if len(messages) == 1:
            yield {0: DeltaThinkingPart(content='hmm')}
            yield '## Answer\n\nIt is *42*.'
            return
        replies.append(await shell.commands.execute_async('/copy'))
        yield 'Second answer'

    console = Console(file=io.StringIO())
    shell = create_shell(
        Agent(FunctionModel(stream_function=model)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=console,
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
    )
    assert '/copy: Copy the last response' in await shell.commands.execute_async('/help')
    assert shell.commands.runs_during_turn('/copy')
    assert shell.commands.runs_during_turn('/copy 2')
    assert await shell.commands.execute_async('/copy') == 'No response to copy yet.'

    await shell.session.prompt('first')
    await shell.session.prompt('second')
    # Mid-turn, the running turn's response is not complete yet, so the first turn's is copied.
    assert replies == ['Copied the last response (22 characters).']
    assert await shell.commands.execute_async('/copy') == 'Copied the last response (13 characters).'
    # Headless, with no editor, the clipboard escape goes to the console's own output.
    terminal = console.file
    assert clipboard == [('## Answer\n\nIt is *42*.', terminal), ('Second answer', terminal)]

    # Without a clipboard command, only a terminal can copy, over OSC 52; a session the browser opened on a server,
    # whose output is no terminal, has none to ask.
    monkeypatch.setattr(text_clipboard, 'copy_command', lambda: None)
    clipboard.clear()
    assert await shell.commands.execute_async('/copy') == (
        "Couldn't copy the last response: "
        'Pax found no clipboard command here, and no terminal to ask to copy over OSC 52.'
    )
    assert clipboard == []
    console.file = tty = _Terminal()
    assert await shell.commands.execute_async('/copy') == 'Copied the last response (13 characters).'
    assert clipboard == [('Second answer', tty)]
    monkeypatch.setattr(text_clipboard, 'copy_command', lambda: ClipboardCommand(argv=('/bin/pbcopy',)))
    console.file = terminal

    # The open editor takes the console's output into its transcript; the OSC 52 request still reaches the terminal.
    monkeypatch.setattr(session_runtime, 'copy_text', text_clipboard.copy_text)
    monkeypatch.setattr(text_clipboard, 'copy_command', lambda: None)
    console.file = tty = _Terminal()
    shell.editor = LivePrompt(
        history=InMemoryHistory(),
        console=console,
        commands=shell.commands,
        images=shell.images,
        interrupts=shell.interrupts,
        toolbar=lambda: [],
    )
    console.file = shell.editor.output
    assert await shell.commands.execute_async('/copy 2') == 'Copied response 2 from the end (22 characters).'
    assert make_clipboard_copy('## Answer\n\nIt is *42*.') in tty.getvalue()
