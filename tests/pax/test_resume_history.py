"""`/resume` shows the restored conversation in the live panel, the way its turns streamed."""

import io
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from pydantic_ai import Agent
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultSource,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import chat
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.monty_cells import MontyCell, MontyCellPart
from pydantic_ai_pax.runtime.peer_input import peer_message
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.ui.prompt.prompt_surface import LEAVE, PromptSurface
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.history import render_history, turn_starts
from pydantic_ai_pax.ui.rendering.rendering import StreamRenderer
from tests._timeouts import READINESS_WAIT_TIMEOUT


def turn(index: int) -> list[ModelMessage]:
    run = f'run-{index}'
    return [
        ModelRequest(parts=[UserPromptPart(f'prompt {index}')], run_id=run),
        ModelResponse(parts=[TextPart(f'answer {index}')], run_id=run),
    ]


async def rendered(messages: list[ModelMessage], *, turns: int = 10, thinking: bool = True) -> str:
    output = io.StringIO()
    console = Console(file=output, width=80)
    renderer = StreamRenderer(console, stop_loading=lambda: None, show_thinking=thinking, smooth=False)
    await render_history(messages, console=console, renderer=renderer, turns=turns)
    return Text.from_ansi(output.getvalue()).plain


def test_turns_start_at_prompts_not_tool_results_steers_or_context() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('summary of earlier work')]),
        ModelRequest(parts=[UserPromptPart('!ls output')]),
        ModelRequest(parts=[UserPromptPart('first')], run_id='a'),
        ModelResponse(parts=[ToolCallPart('shell', {'command': 'ls'}, tool_call_id='t1')], run_id='a'),
        ModelRequest(parts=[ToolReturnPart('shell', 'ok', tool_call_id='t1')], run_id='a'),
        ModelRequest(parts=[UserPromptPart('steer')], run_id='a'),
        ModelRequest(parts=[ToolReturnPart('shell', 'again', outcome='retried'), UserPromptPart('fix')], run_id='b'),
        ModelRequest(parts=[UserPromptPart('second')], run_id='c'),
    ]
    assert turn_starts(messages) == [1, 2, 7]


async def test_only_the_latest_turns_are_shown() -> None:
    messages = [message for index in range(4) for message in turn(index)]
    text = await rendered(messages, turns=2)
    assert text.startswith('2 earlier turns not shown; the model still has them.')
    assert 'prompt 1' not in text and 'answer 1' not in text
    assert text.index('> prompt 2') < text.index('answer 2') < text.index('> prompt 3') < text.index('answer 3')
    assert (await rendered(messages, turns=3)).startswith('1 earlier turn not shown;')
    assert 'not shown' not in await rendered(messages, turns=4)


async def test_steers_are_not_echoed_but_their_tool_results_are_replayed() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start')], run_id='a'),
        ModelResponse(parts=[ToolCallPart('grep', {'pattern': 'x', 'path': '.'}, tool_call_id='g1')], run_id='a'),
        ModelRequest(
            parts=[ToolReturnPart('grep', 'a.py:1:x', tool_call_id='g1'), UserPromptPart('steer now')], run_id='a'
        ),
        ModelResponse(parts=[TextPart('steered answer')], run_id='a'),
    ]
    output = io.StringIO()
    console = Console(file=output, width=80)
    renderer = StreamRenderer(console, stop_loading=lambda: None, show_tool_output=True, smooth=False)
    await render_history(messages, console=console, renderer=renderer)
    text = output.getvalue()
    assert '> start' in text and 'steer now' not in text
    assert text.index("● grep 'x' in '.'") < text.index('a.py:1:x') < text.index('steered answer')


async def test_prompts_answers_thinking_and_tool_calls_render_like_a_live_turn() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[SystemPromptPart('system'), UserPromptPart(['look', BinaryContent(b'x', media_type='image/png')])]
        ),
        ModelResponse(
            parts=[
                ThinkingPart('pondering'),
                TextPart('**checking**'),
                NativeToolCallPart(tool_name='web_search', tool_call_id='w1'),
                NativeToolReturnPart('web_search', [{'url': 'https://ai.pydantic.dev/'}], tool_call_id='w1'),
                ToolCallPart('grep', {'pattern': 'needle', 'path': 'src'}, tool_call_id='g1'),
                ToolCallPart('lookup', {'key': 'value'}, tool_call_id='l1'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('grep', 'src/a.py:1:needle', tool_call_id='g1'),
                ToolReturnPart('lookup', 'bad key', tool_call_id='l1', outcome='retried'),
                RetryFeedbackPart('output invalid', retry=RetryInfo(cause='model_retry')),
            ]
        ),
        ModelResponse(parts=[TextPart('found it')]),
    ]
    text = await rendered(messages)
    assert '> look\n  [attachment]' in text
    assert text.index('checking') < text.index('● web_search (provider)') < text.index("● grep 'needle' in 'src'")
    assert '● web_search (provider)\n  ⎿ 1 result: ai.pydantic.dev\n' in text
    assert text.index('Thinking pondering') < text.index('checking')
    assert text.index("● grep 'needle' in 'src'") < text.index('● lookup key="value"') < text.index('found it')
    assert 'system' not in text and 'output invalid' not in text
    assert 'pondering' not in await rendered(messages, thinking=False)


async def test_saved_shell_output_is_shown_on_resume() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                ShellOutputPart(
                    command='git status',
                    exit_code=0,
                    content='Exit code 0\n\nstdout:\nchanged\x1b\x07\n\nstderr:\n',
                    source=ToolResultSource(tool_name='user_shell'),
                ),
            ]
        )
    ]
    text = await rendered(messages)
    assert r'changed\x1b\x07' in text
    assert text.index('$ git status') < text.index('Exit code 0') < text.index('changed')


def saved_prior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Session[None, str]:
    monkeypatch.chdir(tmp_path)
    return Session(
        Agent(TestModel(call_tools=[], custom_output_text='saved answer')),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )


async def test_saved_monty_cell_resumes_as_its_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cell sent with a prompt loads back as a `MontyCellPart` and is shown ahead of it; no provider is involved."""
    prior = saved_prior(tmp_path, monkeypatch)
    cell = MontyCell(code='x = 1', returned='{"result": 1}').part()
    prior._monty_notes.append((prior.summary.id, cell))  # pyright: ignore[reportPrivateUsage]
    await prior.prompt('what is x?')
    resumed = saved_prior(tmp_path, monkeypatch)
    await resumed.resume(prior.conversation_id)
    [loaded] = [
        part
        for message in resumed.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, MontyCellPart)
    ]
    assert (loaded.code, loaded.content, loaded.source) == (cell.code, cell.content, cell.source)
    text = await rendered(list(resumed.messages))
    assert text.index('x = 1') < text.index('-> 1') < text.index('what is x?')


async def test_resume_replaces_the_live_panel_with_the_restored_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prior = saved_prior(tmp_path, monkeypatch)
    await prior.prompt('saved turn')
    surfaces: list[PromptSurface] = []

    class Surface(PromptSurface):
        def paint(self, rows: tuple[str, ...], *, select_pinned: bool = False) -> None:
            surfaces.append(self)
            super().paint(rows, select_pinned=select_pinned)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    output = io.StringIO()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), anyio.fail_after(10):
        pipe.send_text(f'hello\r/resume {prior.summary.id}\r/exit\r')
        await chat(
            Agent(TestModel(call_tools=[], custom_output_text='fresh answer')),
            deps=None,
            console=Console(file=output, force_terminal=True, width=80, height=24),
            store=SettingsStore(tmp_path / 'settings.db'),
            # A compact panel prints the conversation into scrollback when `/resume` takes over.
            settings=Settings(model=None, session_namer=False, full_screen=True),
        )
    text = '\n'.join(Text.from_ansi(row).plain for row in surfaces[0].transcript.frame(width=200, height=200).rows)
    assert '> hello' not in text and 'fresh answer' not in text
    assert text.count('/new starts a session') == 1
    assert text.index('> saved turn') < text.index('saved answer') < text.index('Resumed')
    # Like `/clear`, the exit printout forgets the replaced conversation and keeps the resumed one.
    printed = Text.from_ansi(output.getvalue().rsplit(LEAVE, 1)[1]).plain
    assert '> hello' not in printed
    assert printed.index('> saved turn') < printed.index('Resumed') < printed.index('Goodbye.')


async def test_resumed_and_typed_prompts_carry_the_palette_tint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a palette, prompts restored by `/resume` and prompts typed after it share its tint."""
    monkeypatch.setenv('COLORTERM', 'truecolor')
    prior = saved_prior(tmp_path, monkeypatch)
    await prior.prompt('saved turn')
    surfaces: list[PromptSurface] = []

    class Surface(PromptSurface):
        def paint(self, rows: tuple[str, ...], *, select_pinned: bool = False) -> None:
            surfaces.append(self)
            super().paint(rows, select_pinned=select_pinned)

    monkeypatch.setattr('pydantic_ai_pax.ui.prompt.live_prompt.PromptSurface', Surface)
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        anyio.fail_after(READINESS_WAIT_TIMEOUT),
    ):
        pipe.send_text(f'/resume {prior.summary.id}\r/exit\r')
        await chat(
            Agent(TestModel(call_tools=[], custom_output_text='fresh answer')),
            deps=None,
            # Truecolour, matching `COLORTERM` above.
            console=Console(file=io.StringIO(), force_terminal=True, color_system='truecolor', width=80, height=24),
            store=SettingsStore(tmp_path / 'settings.db'),
            settings=Settings(model=None, session_namer=False, theme='tokyo_night'),
        )
    # Framed under the palette, as the transcript repaints lines in the theme selected when it draws them.
    with theme.use(lambda: 'tokyo_night'):
        rows = [Text.from_ansi(row) for row in surfaces[0].transcript.frame(width=200, height=200).rows]
    prompts = [row for row in rows if row.plain.startswith('> ')]
    assert [row.plain for row in prompts] == ['> saved turn', '> /exit']
    for row in prompts:
        background = row.get_style_at_offset(Console(), 2).bgcolor
        assert background is not None and background.triplet is not None
        assert background.triplet.hex == '#2e303f'


async def test_startup_resume_shows_history_below_the_startup_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prior = saved_prior(tmp_path, monkeypatch)
    await prior.prompt('earlier turn')
    output = io.StringIO()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text('/exit\r')
        await chat(
            Agent(TestModel()),
            deps=None,
            console=Console(file=output),
            store=SettingsStore(tmp_path / 'settings.db'),
            settings=Settings(model=None, session_namer=False),
            resume=prior.summary.id,
        )
    text = output.getvalue()
    assert text.index('/new starts a session') < text.index('> earlier turn') < text.index('saved answer')
    assert text.index('saved answer') < text.index('Resumed')


def ping() -> str:
    return 'ok'


def pong() -> str:
    return 'ok'


async def test_resumed_tool_calls_replay_in_the_chosen_tool_call_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    prior = Session(
        Agent(TestModel(custom_output_text='saved answer'), tools=[ping, pong]),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )
    await prior.prompt('earlier turn')
    output = io.StringIO()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text('/exit\r')
        await chat(
            Agent(TestModel()),
            deps=None,
            console=Console(file=output),
            store=SettingsStore(tmp_path / 'settings.db'),
            settings=Settings(model=None, session_namer=False, tool_calls='grouped'),
            resume=prior.summary.id,
        )
    assert '● ping 1, pong 1\n\nsaved answer' in output.getvalue()


async def test_fork_replay_on_released_compact_surface_prints_every_reply(tmp_path: Path) -> None:
    """Replaying history on a released compact `PromptSurface` must not drop replies before `PartEndEvent` flushes them."""
    replies = iter(['first reply', 'second reply', 'third reply'])
    session = Session(
        Agent(TestModel(call_tools=[], custom_output_text='unused')),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )
    session.agent = Agent(TestModel(call_tools=[], custom_output_text=next(replies)))
    await session.prompt('first prompt')
    session.agent = Agent(TestModel(call_tools=[], custom_output_text=next(replies)))
    await session.prompt('second prompt')
    session.agent = Agent(TestModel(call_tools=[], custom_output_text=next(replies)))
    await session.prompt('third prompt')

    output = io.StringIO()
    tick = iter(float(i) for i in range(1, 1000))
    surface = PromptSurface(output=output, size=lambda: (80, 24), clock=lambda: next(tick))
    console = Console(file=surface, force_terminal=True, width=80, height=24)

    async def show_resumed() -> None:
        renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False)
        await render_history(session.messages, console=console, renderer=renderer)

    session.on_resumed = show_resumed
    surface.paint(('> ',))
    surface.release()

    await session.fork(message_count=4, title_suffix=' (fork)')

    plain = Text.from_ansi(output.getvalue()).plain
    assert plain.index('> first prompt') < plain.index('first reply')
    assert plain.index('first reply') < plain.index('> second prompt') < plain.index('second reply')
    assert 'third prompt' not in plain and 'third reply' not in plain
    assert surface.transcript.printed(width=80) == ''


@pytest.mark.parametrize(
    'saved',
    [
        ShellOutputPart(
            command='git status', exit_code=0, content='Exit code 0', source=ToolResultSource(tool_name='user_shell')
        ),
        MontyCell(code='x = 1', returned='Exit code 0').part(),
    ],
)
async def test_saved_user_output_follows_the_tool_call_group_before_it(saved: ShellOutputPart | MontyCellPart) -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('look')], run_id='a'),
        ModelResponse(
            parts=[
                ToolCallPart('shell', {'command': 'ls'}, tool_call_id='s1'),
                ToolCallPart('shell', {}, tool_call_id='s2'),
            ],
            run_id='a',
        ),
        ModelRequest(
            parts=[ToolReturnPart('shell', 'x', tool_call_id='s1'), ToolReturnPart('shell', 'y', tool_call_id='s2')],
            run_id='a',
        ),
        ModelRequest(parts=[saved]),
    ]
    output = io.StringIO()
    console = Console(file=output, width=80)
    renderer = StreamRenderer(console, stop_loading=lambda: None, smooth=False, tool_calls='grouped')
    await render_history(messages, console=console, renderer=renderer)
    text = Text.from_ansi(output.getvalue()).plain
    assert text.index('● shell 2') < text.index('Exit code 0')


async def test_resumed_peer_messages_show_with_their_sender() -> None:
    """Not a VCR test: renders synthetic saved history and makes no model request."""
    messages: list[ModelMessage] = [
        *turn(0),
        ModelRequest(parts=[peer_message('look at\nthis', sender='reviewer', recipient='x')], run_id='peer'),
        ModelResponse(parts=[TextPart('looked')], run_id='peer'),
        ModelRequest(parts=[peer_message('and this', sender='bob', recipient='x')], run_id='peer'),
    ]
    text = await rendered(messages)
    assert 'message from reviewer: look at this\n\nlooked' in text
    assert text.count('message from bob: and this') == 1, 'a steer into a shown run still shows'
