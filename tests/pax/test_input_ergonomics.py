"""Input requirements exercised through the composer, decoder and shared settings store.

Not a VCR test module: these composer controls are pure key/state machines issuing no provider requests, so a
cassette test cannot reach them.
"""

from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import anyio
import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from pydantic import ValidationError
from rich.console import RenderableType
from rich.text import Text
from termflow.ansi.utils import visible_length

from pydantic_ai import Agent, AgentStreamEvent
from pydantic_ai.messages import (
    BinaryContent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_pax.builtin_plugins.ask_user_menu import TerminalAnswerer
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.input_bindings import BusyDelivery, InputBindings, KeyboardLabels, QuestionSubmit
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import ComposerAnswerer
from pydantic_ai_pax.plugins.menus import CloseMenu
from pydantic_ai_pax.runtime.permissions import decision
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.session import Session
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.input_menu import input_menu
from pydantic_ai_pax.ui.menus.question_menu import QuestionMenu
from pydantic_ai_pax.ui.prompt.input_setup import KeyTest
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.prompt.prompt_keys import PromptKeys
from pydantic_ai_pax.ui.prompt.prompt_questions import PromptQuestions
from pydantic_ai_pax.ui.prompt.prompt_queue import PromptWakeup
from tests.conftest import no_leaked_tasks
from tests.pax.dialog_script import Back, Pick, ScriptedDialogs
from tests.pax.menu_script import Script, pick
from tests.pax.surface_terminal import SurfaceTerminal
from tests.pax.test_live_prompt import editor, highlighted, popup_shows
from tests.pax.test_permissions import request as permission_request
from tests.pax.test_session_runtime import runtime_over
from tests.pax.test_steering import running


def composer(live: LivePrompt) -> ComposerAnswerer:
    """The composer of the session `live` shows, as `SessionRuntime.ask_in_composer` reaches it once shown."""

    async def ask(request: AskUserRequest, /, *, approval: bool, preamble: RenderableType | None) -> AskUserResponse:
        return await live.questions.ask(request, approval=approval, preamble=preamble)

    return ask


class Steered(list[str]):
    """A `LivePrompt.steer` that accepts and records every prompt steered into the running turn."""

    def __call__(self, text: str) -> bool:
        self.append(text)
        return True


def test_defaults_aliases_and_collisions() -> None:
    settings = Settings()
    assert (settings.keyboard_labels, settings.question_submit) == ('neutral', 'ask')
    assert [
        settings.input_bindings.action(key) for key in ('enter', 'alt-enter', 'shift-enter', 'ctrl-j', 'f2', 'f4')
    ] == [
        'send',
        'steer',
        'newline',
        'newline',
        'question',
        'queue',
    ]
    assert InputBindings(send='ctrl-enter').action('enter') == 'send'
    assert InputBindings(steer='option-enter').action('alt-enter') == 'steer'
    assert InputBindings(question='option-a', queue='cmd-shift-enter').action('alt-a') == 'question'
    assert InputBindings(question='option-a', queue='cmd-shift-enter').action('super-shift-enter') == 'queue'
    assert InputBindings(question='ctrl-t', queue='alt-q').action('ctrl-t') == 'question'
    assert InputBindings(question='ctrl-t', queue='alt-q').action('alt-q') == 'queue'
    for key in ('ctrl-enter', 'ctrl-shift-enter', 'ctrl-m', 'enter'):
        with pytest.raises(ValidationError, match='collide'):
            InputBindings(newline=key)
    for key in ('enter', 'f4'):
        with pytest.raises(ValidationError, match='collide'):
            InputBindings(question=key)
    with pytest.raises(ValidationError, match='collide'):
        InputBindings(question='option-q', queue='alt-q')
    for key in ('ctrl-c', 'ctrl-j', 'ctrl-n', 'paste', 'escape', 'ctrl-x ctrl-s', 'a'):
        with pytest.raises(ValidationError, match='Choose a decoded key'):
            InputBindings(send=key)
    assert InputBindings().label('steer', keyboard='mac') == 'Option+Return'
    assert InputBindings().label('steer', keyboard='pc') == 'Alt+Enter'
    assert InputBindings().label('question', keyboard='mac') == 'F2'
    assert InputBindings().label('queue', keyboard='mac') == 'F4'
    assert InputBindings(question='alt-a', queue='alt-q').label('question', keyboard='mac') == 'Option+A'
    assert InputBindings(question='alt-a', queue='alt-q').label('question', keyboard='pc') == 'Alt+A'
    assert InputBindings(question='alt-a', queue='alt-q').label('queue', keyboard='mac') == 'Option+Q'
    assert InputBindings(question='alt-a', queue='alt-q').label('queue', keyboard='neutral') == 'Alt+Q'
    assert InputBindings(steer='cmd-enter').label('steer', keyboard='mac') == 'Cmd+Return'
    assert InputBindings(question='ctrl-t').label('question', keyboard='mac') == 'Ctrl+T'


async def test_remapped_composer_and_hints_use_effective_bindings() -> None:
    async with editor() as (live, pipe, _):
        live.bindings = lambda: InputBindings(send='ctrl-s', steer='alt-s', newline='enter')
        live.keyboard_labels = lambda: 'mac'
        pipe.send_text('one\rtwo\nthree\x13')
        assert await live.read() == 'one\ntwo\nthree'
        # Newline keeps naming Ctrl+J, which every terminal sends.
        live.input_changed = lambda: True
        hint = 'Ctrl+S: send - F4 Delivery - Ctrl+J newline - /input'
        assert live.input_hint() == hint
        assert live.key_label('steer') == 'Option+S'
        assert live.key_label('question') == 'F2'
        assert live.key_label('queue') == 'F4'
        assert hint in Text.from_ansi('\n'.join(live.frame())).plain
        live.steer = steered = Steered()
        live.feed('paste', 'steering')
        live.feed('alt-s')
        assert steered == ['steering']
        assert live.queued_messages == ()


@pytest.mark.parametrize('sequence', ['\x1bm', '\x1b[109;3u'])
async def test_alt_m_follows_remapped_steer_without_changing_enter(sequence: str) -> None:
    async with editor() as (live, pipe, _):
        live.bindings = lambda: InputBindings(steer='alt-s')
        live.steer = steered = Steered()
        pipe.send_text(f'steer{sequence}send\r')
        assert await live.read() == 'send'
        assert steered == ['steer']


@pytest.mark.parametrize('key', ['ctrl-enter', 'ctrl-j'])
async def test_windows_ctrl_enter_follows_a_remapped_steer_binding(key: str) -> None:
    """Where Ctrl+Enter steers, it and the Ctrl+J older terminals send for it steer with the steer binding."""
    async with editor() as (live, _, _):
        live.ctrl_enter_steers = True
        live.bindings = lambda: InputBindings(steer='alt-s')
        live.steer = steered = Steered()
        live.feed('paste', 'steering')
        live.feed(key)
        assert steered == ['steering']
        assert live.key_label('steer') == 'Ctrl+Enter'
        # Ctrl+J steers here, so the hints name the newline binding instead.
        assert 'Shift+Enter newline' in live.input_hint()
        assert 'Ctrl+J' not in live.input_hint()


async def test_explicit_key_capture_never_executes_and_hides_draft() -> None:
    async with editor() as (live, pipe, _):
        live.buffer.replace('private draft')
        cursor = live.buffer.cursor
        live.calibration.start()
        for key in ('enter', 'alt-enter', 'ctrl-c', 'escape', 'ctrl-d', 'ctrl-j', 'ctrl-n'):
            live.feed(key)
            assert live.queued_messages == ()
            assert live.buffer.text == 'private draft'
            assert live.buffer.cursor == cursor
            assert 'private draft' not in '\n'.join(live.frame())
        assert live.calibration.input_action('ctrl-n') == 'steer oldest queued prompt'
        live.feed('enter')
        assert live.calibration.test is not None
        assert 'cannot be recovered' in live.calibration.test.report
        assert 'or Alt+M' in live.calibration.test.report
        assert 'Ctrl+J' in live.calibration.test.report
        pipe.send_text('\x1b[200~typeahead\nnot submitted\x1b[201~\r\r')
        live.keys.read()
        assert live.queued_messages == ()
        assert 'typeahead\nnot submitted' in live.buffer.text
        live.feed('ctrl-g')
        live.feed('enter')
        assert live.queued_messages == ()
        await anyio.lowlevel.checkpoint()
        assert live.calibration.test is None
        assert 'private draft' in Text.from_ansi('\n'.join(live.frame())).plain


async def test_calibration_reports_page_keys_without_scrolling_or_changing_draft(tmp_path: Path) -> None:
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, _ = runtime_over(process, tmp_path / 'project')
    terminal = SurfaceTerminal(width=80, height=24)
    async with editor(output=terminal) as (live, _, _):
        runtime.editor = live
        live.output.write('\n'.join(f'Transcript row {index}' for index in range(100)) + '\n')
        live.buffer.replace('private draft')
        live.paint()
        live.feed('pageup')
        await anyio.lowlevel.checkpoint()
        await runtime.commands.execute_async('/input test')
        anchor = live.output.view.anchor
        assert anchor is not None
        last_row = [row.split()[:3] for row in terminal.lines() if row.startswith('Transcript row')][-1]
        cursor = live.buffer.cursor
        for key, action in (('pageup', 'page up'), ('pagedown', 'page down')):
            live.feed(key)
            assert f'Decoded: {key}; action: {action}.' in ''.join(live.frame())
            assert live.output.view.anchor == anchor
            assert [row.split()[:3] for row in terminal.lines() if row.startswith('Transcript row')][-1] == last_row
            assert live.buffer.text == 'private draft'
            assert live.buffer.cursor == cursor
            assert live.queued_messages == ()


async def test_setup_actions_save_reset_and_cancel(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    context = CommandContext(settings=Settings(model=None), store=store, apply_setting=lambda key, settings: None)
    tested: list[bool] = []
    menu = input_menu(context, start_test=lambda: tested.append(True))
    rows = {row.key: row for row in menu.source.rows()}
    assert {
        'send',
        'steer',
        'newline',
        'question',
        'queue',
        'test',
        'input.keyboard_labels',
        'input.questions',
        'input.question_submit',
        'input.busy_delivery',
    } == rows.keys()
    assert menu.source.current(rows['send']) == 'enter'
    assert menu.source.current(rows['question']) == 'f2'
    assert menu.source.current(rows['queue']) == 'f4'
    assert await menu.actions['send'](ScriptedDialogs([Back()])) == ()
    await menu.actions['send'](ScriptedDialogs([Pick(value='ctrl-s')]))
    assert context.settings.input_bindings.action('ctrl-s') == 'send'
    assert context.settings.input_bindings.action('enter') is None
    swapped = await menu.actions['newline'](ScriptedDialogs([Pick(value='ctrl-s')]))
    assert swapped[-1] == 'Newline is now ctrl-s; Send moved to shift-enter.'
    assert (context.settings.input_bindings.send, context.settings.input_bindings.newline) == ('shift-enter', 'ctrl-s')
    await menu.actions['send'](ScriptedDialogs([Pick(value='ctrl-s')]))
    await menu.actions['question'](ScriptedDialogs([Pick(value='ctrl-t')]))
    assert context.settings.input_bindings.question == 'ctrl-t'
    swapped_queue = await menu.actions['queue'](ScriptedDialogs([Pick(value='ctrl-t')]))
    assert swapped_queue[-1] == 'Queue is now ctrl-t; Question moved to f4.'
    assert (context.settings.input_bindings.question, context.settings.input_bindings.queue) == ('f4', 'ctrl-t')
    menu.source.reset(rows['queue'])
    assert (context.settings.input_bindings.question, context.settings.input_bindings.queue) == ('ctrl-t', 'f4')
    menu.source.reset(rows['question'])
    assert context.settings.input_bindings.question == 'f2'
    result = await menu.actions['test'](ScriptedDialogs([]))
    assert isinstance(result, CloseMenu) and tested == [True]
    assert 'Saved' in menu.source.apply(rows['input.keyboard_labels'], 'mac')
    assert context.settings.keyboard_labels == 'mac'
    menu.source.reset(rows['send'])
    assert context.settings.input_bindings.send == 'enter'
    assert menu.source.reset(rows['test']) == 'No captured key is saved.'


async def test_choosing_a_key_another_action_holds_swaps_the_two(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    context = CommandContext(settings=Settings(model=None), store=store, apply_setting=lambda key, settings: None)
    menu = input_menu(context, start_test=lambda: None)
    # Enter for a newline and Alt+Enter to send: each step takes a key another action holds.
    assert (await menu.actions['newline'](ScriptedDialogs([Pick(value='enter')])))[-1] == (
        'Newline is now enter; Send moved to shift-enter.'
    )
    assert (await menu.actions['send'](ScriptedDialogs([Pick(value='alt-enter')])))[-1] == (
        'Send is now alt-enter; Steer moved to shift-enter.'
    )
    assert store.load().input_bindings == InputBindings(send='alt-enter', steer='shift-enter', newline='enter')
    assert context.settings.input_bindings.action('enter') == 'newline'


async def test_input_command_resets_every_input_setting_and_hands_key_tests_to_the_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, _ = runtime_over(process, tmp_path / 'project')
    chosen = {
        'input.bindings': '{"send": "ctrl-s"}',
        'input.keyboard_labels': 'mac',
        'input.question_submit': 'answer',
        'input.questions': 'composer',
        'input.busy_delivery': 'next-checkpoint',
    }
    for key, value in chosen.items():
        runtime.context.set_setting([key, value])
    assert {key for key in process.store.overrides() if key.startswith('input.')} == chosen.keys()
    assert await runtime.commands.execute_async('/input reset') == '\n'.join(f'Reset {key}. Applied.' for key in chosen)
    assert not any(key.startswith('input.') for key in process.store.overrides())
    settings = runtime.context.settings
    assert (
        settings.input_bindings,
        settings.keyboard_labels,
        settings.question_submit,
        settings.question_placement,
        settings.busy_delivery,
    ) == (InputBindings(), 'neutral', 'ask', 'picker', 'after-turn')
    with pytest.raises(ValueError, match=r'^Usage: /input \[test\|reset\]$'):
        await runtime.commands.execute_async('/input reset now')
    with pytest.raises(ValueError, match='Key testing needs the terminal composer'):
        await runtime.commands.execute_async('/input test')
    # The bare command opens setup, whose Test row hands capture to the same composer.
    monkeypatch.setattr(dialogs, 'RUNNERS', Script(lists=[pick('test')], choices=[], texts=[]).runners)
    async with editor() as (live, _, _):
        runtime.editor = live
        assert await runtime.commands.execute_async('/input test') == 'Test a key now. Ctrl+G closes.'
        assert live.calibration.test is not None
        live.calibration.end()
        assert await runtime.commands.execute_async('/input') == (
            'Test a key now. Ctrl+G closes; Ctrl+J is the newline fallback.'
        )
        assert live.calibration.test is not None


def question_request(*, batch: bool = False) -> AskUserRequest:
    question = Question(
        header='Approach', question='Which approach?', options=(QuestionOption(label='A'), QuestionOption(label='B'))
    )
    second = Question(
        header='Next', question='Which next step?', options=(QuestionOption(label='C'), QuestionOption(label='D'))
    )
    return AskUserRequest(id='request', questions=(question, second) if batch else (question,))


async def test_question_arrival_keeps_composer_and_explicit_route_moves_draft_once() -> None:
    async with editor() as (live, pipe, _):
        live.buffer.insert('draft')
        live.buffer.cursor = 2
        original = live.buffer
        responses: list[AskUserResponse] = []
        preference: list[QuestionSubmit] = ['ask']
        live.questions.preference = lambda: preference[-1]
        live.questions.remember = preference.append
        answerer = TerminalAnswerer(full_screen=live.suspended, console=live.console, composer=composer(live))

        async def ask() -> None:
            responses.append(await answerer(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            assert live.questions.menu is not None
            assert not live.questions.focused
            assert live.buffer is original and (live.buffer.text, live.buffer.cursor) == ('draft', 2)
            typed = anyio.Event()

            def receive(key: str, data: str) -> None:
                live.feed(key, data)
                typed.set()

            live.keys.feed = receive
            pipe.send_text('X')
            await typed.wait()
            assert live.buffer.text == 'drXaft'
            live.feed('ctrl-z')
            assert live.buffer.text == 'draft'
            live.feed('enter')
            assert live.questions.routing and live.buffer.text == 'draft'
            assert 'Answer target: Approach' in '\n'.join(live.frame())
            live.feed('enter')  # Held Enter cannot select a routing action.
            await anyio.lowlevel.checkpoint()
            live.feed('escape')
            assert live.buffer is original and live.buffer.text == 'draft'
            live.feed('enter')
            await anyio.lowlevel.checkpoint()
            live.feed('r')
            live.feed('a')
            live.feed('enter')
        assert len(responses) == 1
        assert responses[0].answers[0].custom_answer == 'draft'
        assert live.buffer.text == '' and live.queued_messages == ()
        assert preference == ['ask', 'answer']
        assert live.questions.menu is None


async def test_follow_up_choice_does_not_answer_and_cancel_preserves_draft() -> None:
    async with editor() as (live, _, _):
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.feed('paste', 'follow-up')
            live.feed('enter')
            await anyio.lowlevel.checkpoint()
            live.feed('q')
            assert live.queued_messages == ('follow-up',)
            assert live.questions.menu is not None and responses == []
            live.feed('paste', 'keep this draft')
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-c')
        assert responses[0].cancelled
        assert live.buffer.text == 'keep this draft'


async def test_a_focused_question_names_the_composer_keys_once() -> None:
    async with editor() as (live, _, _):
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            frame = Text.from_ansi('\n'.join(live.frame())).plain
            assert 'number/Enter select - Esc composer' in frame
            assert 'F2 composer - Ctrl+J newline - Ctrl+C decline' in frame
            live.feed('3')  # Other: the menu's own footer now names Ctrl+C.
            frame = Text.from_ansi('\n'.join(live.frame())).plain
            assert 'Enter submit - Esc back - Ctrl+C decline' in frame
            assert frame.count('Ctrl+C decline') == 1
            live.feed('ctrl-c')
        assert responses[0].cancelled


@pytest.mark.parametrize('preference', ['ask', 'answer'])
async def test_enter_on_a_highlighted_completion_completes_while_a_question_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preference: QuestionSubmit
) -> None:
    (tmp_path / 'notebook.md').touch()
    (tmp_path / 'notes.md').touch()
    monkeypatch.chdir(tmp_path)
    async with editor() as (live, _, _):
        live.questions.preference = lambda: preference
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            for key in 'look at @no':
                live.feed(key)
            await popup_shows(live, 'notes.md')
            live.feed('tab')
            assert highlighted(live)
            live.feed('enter')
            assert live.buffer.text in ('look at @notebook.md', 'look at @notes.md')
            assert not live.questions.routing and responses == []
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-c')
        assert responses[0].cancelled


async def test_the_hint_row_shows_after_an_input_change_or_while_input_waits() -> None:
    async with editor() as (live, _, _):

        def shown() -> str:
            return Text.from_ansi('\n'.join(live.frame())).plain

        assert 'Ctrl+J newline' not in shown(), "with no input setting changed, the frame is main's"
        live.input_changed = lambda: True
        assert 'Enter: send - F4 Delivery - Ctrl+J newline - /input' in shown()
        live.input_changed = lambda: False
        live.questions.preference = lambda: 'follow-up'
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            assert 'Enter: queue follow-up - F2 choices' in shown()
            live.feed('paste', 'next step')
            live.feed('enter')
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-c')
        assert responses[0].cancelled and live.queued_messages == ('next step',)
        assert 'Ctrl+J newline' not in shown(), 'queued entries keep main frame'
        live.edit_queue_entry(live.queued_prompts()[0])
        assert "Editing - won't send while you edit it" in shown()
        assert 'Ctrl+J newline' not in shown(), 'a held edit keeps main frame and its own row'


async def test_remembered_follow_up_queues_the_draft_without_routing() -> None:
    async with editor() as (live, _, _):
        live.questions.preference = lambda: 'follow-up'
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            assert live.input_hint().startswith('Enter: queue follow-up -')
            live.feed('paste', 'next step')
            live.feed('enter')
            assert not live.questions.routing
            assert live.queued_messages == ('next step',) and live.buffer.text == ''
            assert live.questions.menu is not None and responses == []
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-c')
        assert responses[0].cancelled
        assert live.queued_messages == ('next step',)


async def test_batch_requires_explicit_next_question_intent_and_paste_never_selects() -> None:
    async with editor() as (live, _, _):
        live.questions.preference = lambda: 'answer'
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request(batch=True)))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.feed('paste', 'first answer')
            live.feed('enter')
            live.feed('enter')
            await anyio.wait_all_tasks_blocked()
            assert live.questions.menu is not None and live.questions.menu.position == 2
            assert not live.questions.focused
            live.feed('paste', 'second answer')
            live.feed('enter')
            assert live.questions.routing  # Remembered answer does not consume the next question blindly.
            await anyio.lowlevel.checkpoint()
            live.feed('enter')
            assert not responses
            live.feed('a')
            live.feed('enter')
        assert [answer.custom_answer for answer in responses[0].answers] == ['first answer', 'second answer']


async def test_focused_question_uses_remapped_send_and_ctrl_j_only_inserts_newline() -> None:
    async with editor() as (live, _, _):
        live.bindings = lambda: InputBindings(send='ctrl-s', steer='alt-enter', newline='shift-enter')
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-j')
            assert live.questions.menu is not None and live.questions.menu.cursor == 0
            live.feed('down')
            live.feed('down')  # Other.
            live.feed('ctrl-s')
            live.feed('paste', 'line one\nline two')
            live.feed('ctrl-j')
            live.feed('paste', 'line three')
            live.feed('ctrl-s')
        assert responses[0].answers[0].custom_answer == 'line one\nline two\nline three'
        assert live.queued_messages == ()


@pytest.mark.parametrize('preference', ['ask', 'answer', 'follow-up'])
async def test_approval_requires_explicit_focus_regardless_of_question_preference(preference: QuestionSubmit) -> None:
    async with editor() as (live, _, _):
        live.questions.preference = lambda: preference
        answerer = TerminalAnswerer(full_screen=live.suspended, console=live.console, composer=composer(live))
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await answerer.ask_approval(permission_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.feed('paste', 'Approve')
            live.feed('enter')
            live.feed('enter')
            live.feed('alt-enter')
            assert live.questions.menu is not None and responses == []
            assert live.queued_messages == ('Approve',)
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-j')
            assert responses == []
            live.feed('down')
            live.feed('down')
            live.feed('down')  # Other, whose text always denies approval.
            live.feed('enter')
            live.feed('paste', 'Approve')
            live.feed('enter')
        result = decision(responses[0])
        assert not result.approved and not result.remember and result.reason == 'Approve'


async def test_visible_queue_edit_keeps_id_order_and_entire_earlier_draft() -> None:
    async with editor() as (live, _, _):
        live.submit('first')
        live.submit('second')
        first, second = live.queued_prompts()
        live.buffer.insert('earlier draft')
        live.buffer.cursor = 3
        earlier = live.buffer
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        assert 'e Edit - d Remove - s Steer' in '\n'.join(live.frame())
        live.feed('down')
        live.feed('e')
        assert [entry.id for entry in live.runnable_prompts()] == [first.id]
        assert await live.read() == 'first'
        live.buffer.replace('edited second')
        live.feed('enter')
        assert live.queued_prompts()[0].id == second.id
        assert live.buffer is earlier and live.buffer.cursor == 3
        assert live.buffer.text == 'earlier draft'
        assert await live.read() == 'edited second'
        assert live.queued_messages == ()
        live.buffer.undo()
        assert live.buffer.text == ''


async def test_a_key_the_queue_panel_does_not_handle_closes_it_and_reaches_the_draft() -> None:
    """Typing after opening the queue panel keeps every letter, as it does without the panel."""
    async with editor() as (live, _, _):
        live.submit('first')
        (first,) = live.queued_prompts()
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        assert 'e Edit - d Remove - s Steer' in '\n'.join(live.frame())
        live.feed('x')
        assert live.buffer.text == 'x'
        assert 'e Edit' not in '\n'.join(live.frame())
        assert [entry.id for entry in live.queued_prompts()] == [first.id]


@pytest.mark.parametrize('kind', ['letter', 'paste'])
async def test_typing_after_the_panels_entry_ran_reaches_the_draft(kind: str) -> None:
    """The entry selected in the queue panel runs while the panel is open; what is typed next still reaches the draft."""
    async with editor() as (live, _, _):
        live.submit('first')
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        assert await live.read() == 'first'
        if kind == 'letter':
            live.feed('h')
            live.feed('i')
        else:
            live.feed('paste', 'hi')
        assert live.buffer.text == 'hi'


async def test_visible_queue_remove_and_steer_cannot_execute_a_finished_entry() -> None:
    async with editor() as (live, _, _):
        live.steer = steered = Steered()
        live.submit('first')
        live.submit('second')
        live.buffer.insert('draft')
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        assert await live.read() == 'first'
        live.feed('s')  # Selected first already ran; never steer the next entry instead.
        assert steered == [] and live.queued_messages == ('second',)
        assert live.notice == 'That message is no longer queued.' and live.buffer.text == 'draft'
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        live.feed('s')
        assert steered == ['second'] and live.queued_messages == ()
        assert live.buffer.text == 'draft'
        live.submit('remove me')
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        live.feed('d')
        assert live.queued_messages == () and live.buffer.text == 'draft'


async def test_explicit_focused_approval_still_authorizes_only_its_current_call() -> None:
    async with editor() as (live, _, _):
        answerer = TerminalAnswerer(full_screen=live.suspended, console=live.console, composer=composer(live))
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await answerer.ask_approval(permission_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.feed('f2')
            live.feed('enter')  # Same decoder batch as focus: cannot authorize.
            assert not responses
            await anyio.lowlevel.checkpoint()
            live.feed('enter')
        assert decision(responses[0]).approved
        assert not decision(responses[0]).remember


async def test_each_approval_shows_its_command_only_once_its_choices_are_the_ones_answered() -> None:
    shown: list[RenderableType] = []
    questions = PromptQuestions(
        paint=lambda: None, preference=lambda: 'ask', remember=lambda _: None, show=shown.append
    )
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(partial(questions.ask, question_request(), approval=True, preamble='rm -rf first'))
        tasks.start_soon(partial(questions.ask, question_request(), approval=True, preamble='rm -rf second'))
        await anyio.wait_all_tasks_blocked()
        assert shown == ['rm -rf first'], 'the second command waits until the first approval is answered'
        questions.submit(('Approve',))
        await anyio.wait_all_tasks_blocked()
        assert shown == ['rm -rf first', 'rm -rf second']
        questions.submit(None)


async def test_cancelled_question_keeps_images_and_queue_action_draft_inventory() -> None:
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'image bytes', media_type='image/png')
        marker = live.images.attach([image])
        live.buffer.insert('caption ' + marker)
        original = live.buffer
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.questions.ask, question_request())
            await anyio.wait_all_tasks_blocked()
            live.feed('enter')
            await anyio.lowlevel.checkpoint()
            live.feed('a')  # Cannot silently drop an attached image into a text-only answer.
            assert live.questions.routing
            assert live.buffer is original and marker.strip() in live.buffer.text
            tasks.cancel_scope.cancel()
        assert live.questions.menu is None and live.buffer is original
        live.submit('queued')
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        live.feed('e')
        live.paste('edited')
        live.images.retain(live.drafts)
        assert live.images.resolve(original.text)[1] == [image]
        live.feed('escape')
        assert live.buffer is original
        assert live.images.resolve(live.buffer.text)[1] == [image]


@pytest.mark.parametrize(
    ('sequence', 'expected'),
    [
        ('\x1ba', 'alt-a'),
        ('\x1b[97;3u', 'alt-a'),
        ('\x1b[27;3;97~', 'alt-a'),
        ('\x1bq', 'alt-q'),
        ('\x1b[113;3u', 'alt-q'),
        ('\x1b[27;3;113~', 'alt-q'),
        ('\x14', 'ctrl-t'),
        ('\x1b[116;5u', 'ctrl-t'),
        ('\x1b[Q', 'f2'),
        ('\x1b[S', 'f4'),
        ('\x1bOQ', 'f2'),
        ('\x1bOS', 'f4'),
        ('\x1b[1;1Q', 'f2'),
        ('\x1b[1;1S', 'f4'),
    ],
)
@pytest.mark.parametrize('split', [False, True])
async def test_question_and_queue_focus_keys_decode_through_real_input(
    sequence: str, expected: str, split: bool
) -> None:
    received: list[str] = []
    with create_pipe_input() as pipe:
        keys = PromptKeys(source=pipe, feed=lambda key, data: received.append(key), eof=lambda: None)
        try:
            for chunk in sequence if split else [sequence]:
                pipe.send_text(chunk)
                keys.read()
            assert received == [expected]
        finally:
            keys.stop()


@pytest.mark.parametrize('sequence', ['\x1b[P', '\x1b[R'])
async def test_bare_csi_f1_and_f3_stay_unmapped(sequence: str) -> None:
    """Only F2 and F4, which the composer uses, decode from Kitty's bare CSI forms."""
    received: list[str] = []
    with create_pipe_input() as pipe:
        keys = PromptKeys(source=pipe, feed=lambda key, data: received.append(key), eof=lambda: None)
        try:
            pipe.send_text(sequence)
            keys.read()
            assert received == []
        finally:
            keys.stop()


async def test_calibration_preserves_paste_after_incomplete_escape_and_hides_unsupported_contents() -> None:
    async with editor() as (live, _, _):
        live.calibration.start()
        live.keys.dispatch(KeyPress(Keys.Escape, '\x1b'))
        live.keys.dispatch(KeyPress('[', '['))
        live.keys.dispatch(KeyPress(Keys.BracketedPaste, 'sensitive pasted payload'))
        assert live.buffer.text == 'sensitive pasted payload'
        assert 'sensitive' not in '\n'.join(live.frame())
        # A late cursor-position reply is the terminal answering a query, not a key the user pressed.
        assert live.calibration.test is not None
        report = live.calibration.test.report
        live.keys.dispatch(KeyPress(Keys.CPRResponse, '\x1b[12;1R'))
        assert live.calibration.test.report == report
        # An unsupported CSI report reaches calibration through the decoder, without its contents.
        for char in '\x1b[999u':
            live.keys.dispatch(KeyPress(Keys.Escape if char == '\x1b' else char, char))
        assert 'Unsupported terminal key report' in live.calibration.test.report
        assert '999' not in live.calibration.test.report
        assert live.queued_messages == ()


@pytest.mark.parametrize(
    'keyboard, enter, alt, logo',
    [('mac', 'Return', 'Option', 'Cmd'), ('pc', 'Enter', 'Alt', 'Win'), ('neutral', 'Enter', 'Alt', 'Super')],
)
async def test_physical_enter_labels_follow_effective_bindings(
    keyboard: KeyboardLabels, enter: str, alt: str, logo: str
) -> None:
    assert InputBindings(steer='super-enter').label('steer', keyboard=keyboard) == f'{logo}+{enter}'
    async with editor() as (live, _, _):
        live.keyboard_labels = lambda: keyboard
        assert live.bindings().label('send', keyboard=live.keyboard_labels()) == enter
        assert live.bindings().label('newline', keyboard=live.keyboard_labels()) == f'Shift+{enter}'
        assert f'{enter}: send' in live.input_hint()
        live.calibration.start()
        live.feed('enter')
        assert live.calibration.test is not None
        assert f'{enter}/Ctrl+M share' in live.calibration.test.report
        assert f'{alt}+{enter}' in live.calibration.test.report
        live.calibration.end()
        live.bindings = lambda: InputBindings(send='alt-shift-enter', steer='super-shift-enter', newline='enter')
        assert live.bindings().label('send', keyboard=live.keyboard_labels()) == f'{alt}+Shift+{enter}'
        assert f'{alt}+Shift+{enter}: send' in live.input_hint()
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.questions.ask, question_request())
            await anyio.wait_all_tasks_blocked()
            assert f'{alt}+Shift+{enter}' in ' - '.join(
                live.questions.hints(
                    send_label=live.key_label('send'),
                    newline_label=live.key_label('newline'),
                    question_label=live.key_label('question'),
                )
            )
            tasks.cancel_scope.cancel()


async def test_editing_is_not_pending_and_cancel_preserves_reserved_id_and_images() -> None:
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'original image', media_type='image/png')
        marker = live.images.attach([image])
        live.submit('first')
        live.submit('second ' + marker)
        live.submit('third')
        first, second, third = live.queued_prompts()
        live.buffer.insert('earlier draft')
        earlier = live.buffer
        live.edit_queue_entry(second)
        live.buffer.replace('changed without image')
        live.images.retain(live.drafts)
        assert live.images.resolve(second.text)[1] == [image]
        assert live.runnable_prompts() == [first, third]
        frame = Text.from_ansi('\n'.join(live.frame())).plain
        assert "Editing - won't send while you edit it" in frame
        assert 'queued: 2' in frame and 'queued: 3' not in frame
        assert 'Stop editing' not in frame, 'the held edit keeps its own row without the hint row'
        live.input_changed = lambda: True
        frame = Text.from_ansi('\n'.join(live.frame())).plain
        assert 'Save/requeue' in frame and 'Stop editing' in frame
        assert await live.read() == 'first'
        live.feed('escape')
        assert live.buffer is earlier
        assert [entry.id for entry in live.queued_prompts()] == [second.id, third.id]
        assert await live.read() == second.text
        assert await live.read() == 'third'
        assert live.queued_messages == ()


async def test_delivery_mode_is_persistent_and_reachable_without_queued_messages(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    context = CommandContext(settings=Settings(model=None), store=store, apply_setting=lambda key, settings: None)
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: context.settings.busy_delivery

        def remember(mode: BusyDelivery) -> object:
            return context.set_setting(['input.busy_delivery', mode])

        live.remember_busy_delivery = remember
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        frame = '\n'.join(live.frame())
        assert 'New busy: after turn - m change - Esc close' in frame and 'e Edit' not in frame
        live.feed('e')  # Nothing is queued to edit, so the key closes the panel and types into the draft.
        assert live.buffer.text == 'e' and 'm change' not in '\n'.join(live.frame())
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        live.feed('m')
        assert context.settings.busy_delivery == 'next-checkpoint'
        assert SettingsStore(store.path).load().busy_delivery == 'next-checkpoint'
        live.console.size = (40, 12)
        assert 'New busy: next checkpoint - m change' in '\n'.join(live.frame())
        live.feed('escape')
        menu = input_menu(context, start_test=lambda: None)
        row = next(row for row in menu.source.rows() if row.key == 'input.busy_delivery')
        assert row.choices == ('after-turn', 'next-checkpoint')
        menu.source.reset(row)
        assert context.settings.busy_delivery == 'after-turn'
        with pytest.raises(ValidationError):
            store.set('input.busy_delivery', 'interrupt')
        assert store.load().busy_delivery == 'after-turn'


@pytest.mark.parametrize('older_entries', [False, True])
@pytest.mark.parametrize('mode', ['after-turn', 'next-checkpoint'])
async def test_busy_delivery_waits_for_tools_and_reaches_next_feasible_model_request(
    mode: BusyDelivery, older_entries: bool
) -> None:
    """Not a VCR test: events hold each tool call open and release it at a chosen moment, which a recording cannot.

    Delivery depends on when a busy prompt arrives relative to tool completion and the next model request; a cassette
    replays responses but not that ordering.
    """
    started, release, completed = anyio.Event(), anyio.Event(), anyio.Event()
    other_started, other_release, other_completed = anyio.Event(), anyio.Event(), anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        seen.append(list(messages))
        if len(seen) == 1:
            yield {0: DeltaToolCall(name='work', json_args='{}'), 1: DeltaToolCall(name='other_work', json_args='{}')}
        else:
            assert completed.is_set() and other_completed.is_set(), (
                'a model request must wait for all current tool work'
            )
            yield 'done'

    agent = Agent(FunctionModel(stream_function=model))

    @agent.tool_plain
    async def work() -> str:
        started.set()
        await release.wait()
        completed.set()
        return 'tool completed'

    @agent.tool_plain
    async def other_work() -> str:
        other_started.set()
        await other_release.wait()
        other_completed.set()
        return 'other tool completed'

    delivered: list[str] = []

    async def observe(event: AgentStreamEvent) -> None:
        if isinstance(event, EnqueuedMessagesEvent):
            delivered.append(event.enqueue_id)

    session = Session(agent, deps=None, on_stream_event=observe)
    toolbar = 'fixture-model | context: 1%'
    async with editor(toolbar=lambda: [('', toolbar)]) as (live, _, _):
        live.steering_status = session.steering_status

        def check_checkpoint(status: str) -> None:
            rows = live.frame()
            assert Text.from_ansi(rows[-1]).plain.startswith(toolbar)
            assert status in '\n'.join(rows[:-1])
            assert 'new direction' not in '\n'.join(rows)

        live.busy_delivery = lambda: mode
        live.steer = session.steer

        async def run() -> None:
            await session.prompt('start')

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.interrupts.run, run())
            await started.wait()
            await other_started.wait()
            if older_entries:
                live.submit('older')
            live.feed('paste', 'new direction')
            live.feed('enter')
            assert not completed.is_set() and len(seen) == 1
            assert live.interrupts.active
            older = ('older',) if older_entries else ()
            assert live.queued_messages == (older if mode == 'next-checkpoint' else (*older, 'new direction'))
            if mode == 'next-checkpoint':
                if older_entries:
                    assert live.buffer.text == 'new direction'
                    assert 's Steer/promote: next checkpoint' in '\n'.join(live.frame())
                    await anyio.lowlevel.checkpoint()
                    live.feed('s')
                    live.feed('x')  # Also cover starting a new draft before delivery.
                check_checkpoint('Checkpoint queued: 1')
                assert delivered == [] and len(seen) == 1
            release.set()
            await completed.wait()
            await anyio.wait_all_tasks_blocked()
            assert len(seen) == 1 and not other_completed.is_set()
            assert not delivered
            assert ('Checkpoint queued: 1' in '\n'.join(live.frame())) is (mode == 'next-checkpoint')
            other_release.set()
        assert completed.is_set() and other_completed.is_set() and not session.running
        assert len(seen) == 2
        prompts = [
            part.content
            for message in seen[1]
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ]
        expected = int(mode == 'next-checkpoint')
        assert prompts.count('new direction') == len(delivered) == expected
        if expected:
            assert not live.interrupts.active
            live.paint()
            check_checkpoint('Delivered to history: 1')
            assert 'Checkpoint queued' not in '\n'.join(live.frame())
            assert live.buffer.text == ('x' if older_entries else '')
        assert 'older' not in prompts
        assert any(
            isinstance(part, ToolReturnPart) and part.content == 'tool completed'
            for message in seen[1]
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        if older_entries:
            assert await live.read() == 'older'
        if mode == 'after-turn':
            assert await live.read() == 'new direction'
        assert live.queued_messages == ()


@pytest.mark.parametrize('text', ['/help', '!echo explicit', 'clear', '!!interactive'])
async def test_checkpoint_mode_never_smuggles_commands_or_shell_lines(text: str) -> None:
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        live.steer = steered = Steered()
        started, release = anyio.Event(), anyio.Event()

        async def work() -> None:
            started.set()
            await release.wait()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.interrupts.run, work())
            await started.wait()
            live.feed('paste', text)
            live.feed('enter')
            assert steered == []
            assert len(live.queued_messages) == 1
            release.set()
        assert await live.read() == ('/clear' if text == 'clear' else text)


async def test_checkpoint_mode_never_leapfrogs_queue_or_steers_a_saved_edit() -> None:
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        live.steer = steered = Steered()
        started, release = anyio.Event(), anyio.Event()

        async def work() -> None:
            started.set()
            await release.wait()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.interrupts.run, work())
            await started.wait()
            live.submit('/help')
            live.feed('paste', 'behind command')
            live.feed('enter')
            assert steered == [] and live.queued_messages == ('/help',)
            assert live.buffer.text == 'behind command'
            assert 's Steer/promote: next checkpoint' in '\n'.join(live.frame())
            assert 'q Keep queue position: after turn' in '\n'.join(live.frame())
            await anyio.lowlevel.checkpoint()
            live.feed('q')
            entry = live.queued_prompts()[1]
            live.edit_queue_entry(entry)
            live.buffer.replace('saved edit')
            live.feed('enter')
            assert steered == [] and [entry.text for entry in live.runnable_prompts()] == ['/help']
            assert live.buffer.text == 'saved edit'
            assert 'q Keep queue position: after turn' in '\n'.join(live.frame())
            await anyio.lowlevel.checkpoint()
            live.feed('q')
            assert live.queued_prompts()[1].id == entry.id
            assert live.queued_messages == ('/help', 'saved edit')
            release.set()
        assert await live.read() == '/help'
        assert await live.read() == 'saved edit'


@pytest.mark.parametrize('submit', ['enter', 'alt-enter'])
async def test_unavailable_checkpoint_requires_explicit_queue_choice(submit: str) -> None:
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'

        def unavailable(text: str) -> bool:
            return False

        live.steer = unavailable
        async with running(live):
            live.feed('paste', 'during teardown')
            live.feed(submit)
            assert live.queued_messages == () and live.buffer.text == 'during teardown'
            live.console.size = (40, 12)
            assert 'Delivery: next checkpoint requested' in '\n'.join(live.frame())
            assert 'Run not accepting; nothing was sent.' in '\n'.join(live.frame())
            await anyio.lowlevel.checkpoint()
            live.feed('s')
            assert live.queued_messages == () and live.buffer.text == 'during teardown'
            assert 'nothing was sent' in live.notice
            live.feed('q')
            assert live.queued_messages == ('during teardown',)
            assert 'Follow-up (after turn): during teardown' in '\n'.join(live.frame())
            assert 'nothing was sent' not in '\n'.join(live.frame())
            live.feed('escape')
        # The interrupt leaves the queued entry to run next.
        assert live.queued_messages == ('during teardown',) and live.buffer.text == ''


@pytest.mark.parametrize('older_entries', [False, True])
async def test_checkpoint_delivery_and_remembered_answer_never_approve_waiting_tool(older_entries: bool) -> None:
    with no_leaked_tasks():
        async with editor() as (live, _, _):
            live.busy_delivery = lambda: 'next-checkpoint'
            live.questions.preference = lambda: 'answer'
            live.steer = steered = Steered()
            responses: list[AskUserResponse] = []

            answerer = TerminalAnswerer(full_screen=live.suspended, console=live.console, composer=composer(live))

            async def ask() -> None:
                responses.append(await answerer.ask_approval(permission_request()))

            async with running(live):
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(ask)
                    await anyio.wait_all_tasks_blocked()
                    if older_entries:
                        live.submit('/help')
                    live.feed('paste', 'Approve')
                    live.feed('enter')
                    if older_entries:
                        assert steered == [] and not responses
                        await anyio.lowlevel.checkpoint()
                        live.feed('s')
                    assert steered == ['Approve'] and not responses
                    assert not live.questions.focused
                    assert live.queued_messages == (('/help',) if older_entries else ())
                    live.feed('f2')
                    await anyio.lowlevel.checkpoint()
                    live.feed('ctrl-c')
                assert not decision(responses[0]).approved
                live.feed('escape')


@pytest.mark.parametrize('editing', [False, True])
@pytest.mark.parametrize('choice', ['s', 'q', 'escape', 'ctrl-c'])
async def test_mixed_checkpoint_delivery_needs_explicit_choice_without_losing_state(editing: bool, choice: str) -> None:
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        live.steer = steered = Steered()
        live.submit('first')
        live.submit('second')
        live.submit('third')
        first, second, third = live.queued_prompts()
        image = BinaryContent(data=b'earlier image', media_type='image/png')
        marker = live.images.attach([image])
        live.buffer.insert('earlier ' + marker)
        live.buffer.cursor = 3
        earlier = live.buffer
        if editing:
            live.edit_queue_entry(second)
        live.buffer.replace('direction')
        draft = live.buffer
        async with running(live):
            live.feed('enter')
            assert steered == []
            assert live.buffer is draft and draft.text == 'direction'
            live.console.size = (40, 12)
            assert live.runnable_prompts() == ([first, third] if editing else [first, second, third])
            assert 's Steer/promote: next checkpoint' in '\n'.join(live.frame())
            assert 'q Keep queue position: after turn' in '\n'.join(live.frame())
            live.console.size = (80, 24)
            live.images.retain(live.drafts)
            if editing:
                assert live.images.resolve(earlier.text)[1] == [image]
            await anyio.lowlevel.checkpoint()
            live.feed(choice)
            assert steered == (['direction'] if choice == 's' else [])
            if choice in ('escape', 'ctrl-c'):
                assert live.buffer is draft and draft.text == 'direction'
                assert 'Delivery: next checkpoint requested' not in '\n'.join(live.frame())
                if editing:
                    live.feed('escape')  # Cancel the edit separately, restoring its original entry.
                    assert live.buffer is earlier and live.buffer.cursor == 3
                else:
                    assert live.queued_prompts() == [first, second, third]
            elif choice == 's':
                assert live.runnable_prompts() == ([first, third] if editing else [first, second, third])
                if editing:
                    assert live.buffer is earlier and live.buffer.cursor == 3
                    assert live.images.resolve(live.buffer.text)[1] == [image]
                else:
                    assert live.buffer.text == ''
                assert live.history.get_strings().count('direction') == 1
            else:
                assert steered == []
                assert live.queued_messages == (
                    ('first', 'direction', 'third') if editing else ('first', 'second', 'third', 'direction')
                )
                if editing:
                    assert live.queued_prompts()[1].id == second.id
                    assert live.buffer is earlier and live.buffer.cursor == 3
                assert 'Follow-up (after turn): direction' in Text.from_ansi('\n'.join(live.frame())).plain
            pending = live.queued_messages
            live.feed('escape')  # Stop the test's active work; the queue runs next, as after any interrupt.
        assert live.queued_messages == pending


async def test_delivery_choice_cannot_consume_paste_or_same_batch_typeahead() -> None:
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        live.steer = steered = Steered()
        live.submit('older')
        async with running(live):
            live.feed('paste', 'draft')
            live.feed('enter')
            live.feed('s')  # Same decoder batch as Send: typeahead, not an action.
            live.feed('enter')
            assert live.buffer.text == 'drafts' and steered == []
            await anyio.lowlevel.checkpoint()
            live.feed('paste', 'q\ns\n')
            assert live.buffer.text == 'draftsq\ns\n' and steered == []
            live.feed('escape')
            assert live.buffer.text == 'draftsq\ns\n'
            assert live.queued_messages == ('older',)
            live.feed('escape')


async def test_held_edit_delivery_choice_survives_finish_and_restores_reserved_id() -> None:
    with no_leaked_tasks():
        async with editor() as (live, _, _):
            live.busy_delivery = lambda: 'next-checkpoint'
            live.submit('older')
            live.submit('edit me')
            _, held = live.queued_prompts()
            live.buffer.insert('earlier draft')
            earlier = live.buffer
            live.edit_queue_entry(held)
            live.buffer.replace('edited')
            live.feed('enter')  # A held edit still requires the delivery choice even if work just ended.
            assert [entry.text for entry in live.runnable_prompts()] == ['older']
            assert await live.read() == 'older'
            received: list[str] = []

            async def read_next() -> None:
                received.append(await live.read())

            async with anyio.create_task_group() as tasks:
                tasks.start_soon(read_next)
                await anyio.wait_all_tasks_blocked()
                assert received == [] and live.runnable_prompts() == []
                assert 'q Keep queue position: separate turn' in '\n'.join(live.frame())
                live.feed('s')  # No active run: must not silently enqueue or lose the edit.
                assert received == [] and live.buffer.text == 'edited'
                assert 'No active turn; nothing was sent.' in '\n'.join(live.frame())
                live.feed('q')
                assert live.queued_prompts()[0].id == held.id
                assert live.buffer is earlier and live.buffer.text == 'earlier draft'
                assert 'nothing was sent' not in '\n'.join(live.frame())
            assert received == ['edited'] and live.queued_messages == ()


async def test_delivery_choice_rechecks_eligibility_after_draft_changes() -> None:
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        live.steer = steered = Steered()
        live.submit('older')
        async with running(live):
            live.feed('paste', 'eligible')
            live.feed('enter')
            await anyio.lowlevel.checkpoint()
            live.buffer.replace('/help')
            assert 'Steer unavailable: commands/shell/blank' in '\n'.join(live.frame())
            live.feed('s')
            assert steered == [] and live.buffer.text == '/help'
            live.feed('q')
            assert live.queued_messages == ('older', '/help')
            live.feed('escape')


@pytest.mark.parametrize('finish', ['enter', 'escape'])
@pytest.mark.parametrize('remove_all_predecessors', [False, True])
async def test_removing_edit_predecessors_preserves_reserved_order(finish: str, remove_all_predecessors: bool) -> None:
    async with editor() as (live, _, _):
        for text in ('first', 'second', 'third'):
            live.submit(text)
        first, second, third = live.queued_prompts()
        live.recall(backwards=True)
        live.discard(second)
        if remove_all_predecessors:
            live.discard(first)
        live.buffer.replace('edited third')
        live.feed(finish)
        expected = [third] if remove_all_predecessors else [first, third]
        assert live.queued_prompts() == expected
        assert third.text == ('edited third' if finish == 'enter' else 'third')


def test_binding_reset_swaps_with_the_action_holding_the_default(tmp_path: Path) -> None:
    """A reset after `/input` swapped two keys hands the default's holder the key being replaced."""
    store = SettingsStore(tmp_path / 'settings.db')
    store.set('input.bindings', {'send': 'ctrl-s', 'newline': 'enter'})
    context = CommandContext(settings=store.load(), store=store, apply_setting=lambda key, settings: None)
    menu = input_menu(context, start_test=lambda: None)
    row = next(row for row in menu.source.rows() if row.key == 'send')
    assert menu.source.reset(row).endswith('Send is now enter; Newline moved to ctrl-s.')
    assert store.load().input_bindings == InputBindings(send='enter', steer='alt-enter', newline='ctrl-s')
    assert context.settings.input_bindings == store.load().input_bindings


@pytest.mark.parametrize('boundary', ['route', 'question'])
async def test_image_answer_notice_clears_for_new_routing_or_question(boundary: str) -> None:
    async with editor() as (live, _, _):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(live.questions.ask, question_request(batch=True))
            await anyio.wait_all_tasks_blocked()
            marker = live.images.attach([BinaryContent(data=b'image', media_type='image/png')])
            live.buffer.replace('caption ' + marker)
            live.feed('enter')
            await anyio.lowlevel.checkpoint()
            live.feed('a')
            assert 'text only' in live.questions.notice
            await anyio.lowlevel.checkpoint()
            live.feed('escape')
            live.buffer.replace('text only answer')
            if boundary == 'route':
                live.feed('enter')
                assert live.questions.routing
            else:
                live.feed('f2')
                await anyio.lowlevel.checkpoint()
                live.feed('enter')
                await anyio.wait_all_tasks_blocked()
                assert live.questions.menu is not None and live.questions.menu.position == 2
            assert live.questions.notice == ''
            assert 'Queue the draft to keep its images' not in '\n'.join(live.frame())
            tasks.cancel_scope.cancel()


async def test_queue_edit_save_cannot_confirm_a_previously_focused_approval() -> None:
    async with editor() as (live, _, _):
        answerer = TerminalAnswerer(full_screen=live.suspended, console=live.console, composer=composer(live))
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await answerer.ask_approval(permission_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.submit('queued')
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('f4')
            await anyio.lowlevel.checkpoint()
            live.feed('e')
            assert not live.questions.focused and not live.questions.routing
            live.buffer.replace('edited')
            live.feed('enter')
            await anyio.wait_all_tasks_blocked()
            assert responses == [] and live.queued_messages == ('edited',)
            tasks.cancel_scope.cancel()


@pytest.mark.parametrize('queued', [False, True])
async def test_a_key_that_closes_the_queue_panel_cannot_confirm_a_focused_approval(queued: bool) -> None:
    """Opening queue actions drops question focus, so Enter passing through the closing panel never approves."""
    async with editor() as (live, _, _):
        answerer = TerminalAnswerer(full_screen=live.suspended, console=live.console, composer=composer(live))
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await answerer.ask_approval(permission_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            if queued:
                live.submit('queued')
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            assert live.questions.focused
            live.feed('f4')
            await anyio.lowlevel.checkpoint()
            live.feed('enter')
            await anyio.wait_all_tasks_blocked()
            assert responses == []
            assert not live.questions.focused and not live.questions.routing
            tasks.cancel_scope.cancel()


@pytest.mark.parametrize('height', [6, 7, 8, 12, 24])
@pytest.mark.parametrize('editing', [False, True])
async def test_input_hints_fit_without_displacing_pinned_status_or_pending_work(height: int, editing: bool) -> None:
    async with editor() as (live, _, _):
        live.console.size = (100, height)
        live.pinned = lambda: 'PINNED ROW'
        live.input_changed = lambda: True

        def panel(glyph: str) -> list[str]:
            return ['pending work'] * 5

        live.panel = panel
        if editing:
            live.submit('held prompt')
            live.recall(backwards=True)
        frame = [Text.from_ansi(row).plain for row in live.frame()]
        assert len(frame) <= height - 2
        if height >= 7:
            assert any(row.startswith('─') for row in frame)
            if editing:
                assert "Editing - won't send while you edit it" in frame
        if height >= 12:
            assert frame[-2] == 'PINNED ROW'
            assert live.input_hint() in frame
        else:
            assert live.input_hint() not in frame


async def test_mixed_checkpoint_choice_remains_explicit_between_turns() -> None:
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        live.submit('older')
        live.buffer.insert('new direction')
        live.feed('enter')
        assert live.queued_messages == ('older',) and live.buffer.text == 'new direction'
        assert 'q Keep queue position: separate turn' in '\n'.join(live.frame())
        await anyio.lowlevel.checkpoint()
        live.feed('q')
        assert live.queued_messages == ('older', 'new direction')
        assert await live.read() == 'older'
        assert await live.read() == 'new direction'


async def test_short_terminal_never_chooses_an_unseen_approval() -> None:
    async with editor() as (live, _, _):
        answerer = TerminalAnswerer(full_screen=live.suspended, console=live.console, composer=composer(live))
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await answerer.ask_approval(permission_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.console.size = (40, 5)
            live.feed('f2')
            assert not live.questions.focused and 'Enlarge the terminal' in live.notice
            # Six rows leave the composer frame no room, so the focused approval takes the frame.
            live.console.size = (40, 6)
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            assert live.questions.focused
            assert any(row.startswith('> 1.') for row in Text.from_ansi('\n'.join(live.frame())).plain.splitlines())
            live.console.size = (40, 5)
            live.feed('enter')
            assert responses == [] and not live.questions.focused
            live.console.size = (80, 24)
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-c')
        assert not decision(responses[0]).approved


async def test_queue_edit_during_a_history_walk_keeps_the_walked_draft_images() -> None:
    async with editor() as (live, _, _):
        image = BinaryContent(data=b'walked image', media_type='image/png')
        marker = live.images.attach([image])
        live.submit('queued')
        (entry,) = live.queued_prompts()
        live.buffer.history.append('older prompt')
        live.buffer.insert('draft ' + marker)
        walking = live.buffer
        walking.recall(backwards=True)
        assert walking.text == 'older prompt'
        live.edit_queue_entry(entry)
        live.images.retain(live.drafts)
        assert live.images.resolve(walking.saved_draft)[1] == [image]


async def test_second_queue_edit_after_history_search_keeps_the_original_composer() -> None:
    async with editor() as (live, _, _):
        live.submit('a')
        live.submit('b')
        first, second = live.queued_prompts()
        live.buffer.history.append('alpha')
        live.buffer.insert('original')
        original = live.buffer
        live.edit_queue_entry(first)
        live.feed('ctrl-r')
        live.feed('l')  # The match is a new prompt, so the search ends the edit.
        assert live.queued_prompts() == [first, second]
        live.edit_queue_entry(second)
        live.feed('escape')
        assert live.buffer is original and live.buffer.text == 'original'
        assert live.queued_prompts() == [first, second]


async def test_remapped_question_and_queue_bindings_drive_focus_panel_hints_and_calibration() -> None:
    async with editor() as (live, _, _):
        live.bindings = lambda: InputBindings(question='alt-a', queue='ctrl-t')
        live.keyboard_labels = lambda: 'mac'
        live.input_changed = lambda: True
        assert live.calibration.input_action('alt-a') == 'no pending question'
        assert live.calibration.input_action('ctrl-t') == 'queue actions'
        assert live.calibration.input_action('f2') == 'edit'
        assert live.calibration.input_action('f4') == 'edit'
        assert 'Return: send - Ctrl+T Delivery - Ctrl+J newline - /input' in live.input_hint()
        live.submit('first')
        assert 'Ctrl+T Queue: Edit / Remove / Steer / Delivery' in live.input_hint()
        live.feed('f4')
        assert 'e Edit' not in '\n'.join(live.frame())
        live.feed('ctrl-t')
        await anyio.lowlevel.checkpoint()
        assert 'e Edit - d Remove - s Steer' in '\n'.join(live.frame())
        live.feed('ctrl-t')
        assert 'e Edit' not in '\n'.join(live.frame())
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            assert live.calibration.input_action('alt-a') == 'focus question'
            frame = Text.from_ansi('\n'.join(live.frame())).plain
            assert 'Option+A review/answer; keep typing below' in frame
            assert 'Option+A choices' in live.input_hint()
            live.feed('f2')
            assert not live.questions.focused
            live.console.size = (40, 5)
            live.feed('alt-a')
            assert not live.questions.focused and 'Enlarge the terminal' in live.notice
            live.console.size = (80, 24)
            live.feed('alt-a')
            await anyio.lowlevel.checkpoint()
            assert live.questions.focused
            assert (
                'Option+A composer - Ctrl+J newline - Ctrl+C decline' in Text.from_ansi('\n'.join(live.frame())).plain
            )
            live.feed('alt-a')
            assert not live.questions.focused
            live.feed('alt-a')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-c')
        assert responses[0].cancelled

        async def approve() -> None:
            responses.append(await live.questions.ask(question_request(), approval=True))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(approve)
            await anyio.wait_all_tasks_blocked()
            assert 'Option+A review approval' in live.input_hint()
            live.feed('alt-a')
            await anyio.lowlevel.checkpoint()
            live.feed('ctrl-c')
        assert responses[1].cancelled


async def test_question_controls_ignore_what_they_cannot_act_on() -> None:
    async with editor() as (live, _, _):
        questions = live.questions
        questions.submit('no question')  # Nothing waits for an answer.
        questions.answer_draft(live.buffer)
        questions.approval = True
        live.buffer.replace('answer')
        questions.answer_draft(live.buffer)
        assert live.buffer.text == 'answer'
        questions.approval = False
        live.buffer.reset()
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            questions.answer_draft(live.buffer)  # An empty draft answers nothing.
            live.feed('f2')
            assert questions.focused
            # Typeahead decoded before the focused question arms goes to the composer.
            live.feed('x')
            live.feed('paste', 'y')
            assert live.buffer.text == 'xy'
            await anyio.lowlevel.checkpoint()
            live.feed('escape')
            assert not questions.focused
            live.bindings = lambda: InputBindings(send='ctrl-s', newline='shift-enter')
            live.feed('f2')
            await anyio.lowlevel.checkpoint()
            live.feed('enter')  # Enter picks nothing once Send is another key.
            assert questions.menu is not None and questions.focused
            questions.menu.editing_custom = True
            live.feed('escape')  # Leaves the custom answer, not the question.
            assert not questions.menu.editing_custom and questions.focused
            live.feed('ctrl-c')
        assert responses == [AskUserResponse(cancelled=True)]


async def test_queue_panel_pins_typeahead_wrapping_mode_toggle_ctrl_c_and_command_steer(tmp_path: Path) -> None:
    """Pin F4 queue panel behavior end-to-end (not a VCR test: pure composer key/state machine, no provider requests)."""
    store = SettingsStore(tmp_path / 'settings.db')
    context = CommandContext(settings=Settings(model=None), store=store, apply_setting=lambda key, settings: None)
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: context.settings.busy_delivery

        def remember(mode: BusyDelivery) -> object:
            return context.set_setting(['input.busy_delivery', mode])

        live.remember_busy_delivery = remember
        live.steer = Steered()
        live.submit('/help')
        live.submit('second')
        # Unarmed typeahead keeps printable keys and paste in the draft without running panel actions.
        live.feed('f4')
        live.feed('d')
        live.feed('paste', '!')
        live.feed('up')
        assert live.buffer.text == 'd!' and live.queued_messages == ('/help', 'second')
        await anyio.lowlevel.checkpoint()
        # Armed `m` toggles back and forth; Up wraps to the last entry; Ctrl+C closes the panel.
        live.feed('m')
        assert context.settings.busy_delivery == 'next-checkpoint'
        live.feed('m')
        assert context.settings.busy_delivery == 'after-turn'
        live.feed('up')
        assert 'second' in '\n'.join(live.frame())
        live.feed('down')
        assert '/help' in '\n'.join(live.frame())
        live.feed('ctrl-c')
        assert 'e Edit - d Remove - s Steer' not in '\n'.join(live.frame())
        # Steering a command entry from the panel refuses and keeps the entry queued.
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        live.feed('s')
        assert live.notice == 'Cannot steer this input now. Commands and shell lines never steer.'
        assert live.queued_messages == ('/help', 'second')
        # Discarding an entry that already ran reports the stale-entry notice.
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        assert await live.read() == '/help'
        live.feed('d')
        assert live.notice == 'That message is no longer queued.'
        assert live.queued_messages == ('second',)


async def test_delivery_choice_pins_unhandled_keys_discard_and_wake() -> None:
    """Pin delivery choice on idle submit, unhandled keys, discard, and wake (not a VCR test: pure key/state machine)."""
    async with editor() as (live, _, _):
        live.busy_delivery = lambda: 'next-checkpoint'
        # Idle composer with empty queue submits directly without opening the delivery choice.
        live.buffer.replace('idle prompt')
        live.feed('enter')
        assert await live.read() == 'idle prompt'
        live.submit('older')
        live.submit('held')
        _, held = live.queued_prompts()
        live.edit_queue_entry(held)
        live.buffer.replace('edited')
        live.feed('enter')
        await anyio.lowlevel.checkpoint()
        # Unhandled keys stay in the delivery choice without mutating the draft.
        live.feed('x')
        assert live.buffer.text == 'edited'
        assert 'Delivery: next checkpoint requested' in '\n'.join(live.frame())
        # Discarding the held entry closes delivery choice and leaves the draft editable.
        live.discard(held)
        assert 'Delivery: next checkpoint requested' not in '\n'.join(live.frame())
        assert live.buffer.text == 'edited'
        # A wakeup while delivery choice holds an edit does not collapse the edit into the draft.
        live.submit('still-held')
        live.edit_queue_entry(live.queued_prompts()[-1])
        live.buffer.replace('keep-held')
        live.feed('enter')
        assert await live.read() == 'older'
        live.wake()
        with pytest.raises(PromptWakeup):
            await live.read()
        assert 'Delivery: next checkpoint requested' in '\n'.join(live.frame())
        await anyio.lowlevel.checkpoint()
        live.feed('escape')
        assert 'Delivery: next checkpoint requested' not in '\n'.join(live.frame())


async def test_calibration_pins_every_send_route_binding_and_composer_key(tmp_path: Path) -> None:
    """Pin calibration reports for every binding, route, and key (not a VCR test: pure key/state machine)."""
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, _ = runtime_over(process, tmp_path / 'project')
    async with editor() as (live, _, _):
        runtime.editor = live

        def report_for(key: str) -> str:
            live.feed(key)
            return ''.join(live.frame())

        await runtime.commands.execute_async('/input test')
        # Idle composer: send, steer (empty & nonempty), newline, question, queue, and fixed keys.
        assert 'action: send.' in report_for('enter')
        assert 'action: no active steering target.' in report_for('alt-enter')
        assert 'action: newline.' in report_for('shift-enter')
        assert 'action: no pending question.' in report_for('f2')
        assert 'action: queue actions.' in report_for('f4')
        assert 'action: clear draft / exit gesture.' in report_for('ctrl-c')
        assert 'action: dismiss / rewind gesture.' in report_for('escape')
        assert 'action: exit.' in report_for('ctrl-d')
        assert 'action: clear transcript.' in report_for('ctrl-l')
        assert 'action: paste image.' in report_for('ctrl-v')
        assert 'action: paste image.' in report_for('alt-v')
        assert 'action: search history.' in report_for('ctrl-r')
        assert 'action: complete.' in report_for('tab')
        assert 'action: steer oldest queued prompt.' in report_for('ctrl-n')
        assert 'Decoded: text key; action: edit.' in report_for('a')
        assert live.buffer.text == 'a'
        assert 'action: delete.' in report_for('ctrl-d')
        assert 'action: send.' in report_for('alt-enter')

        # Active turn routes: after-turn, next-checkpoint, choose, and active steer/interrupt/escape.
        async with running(live):
            assert 'action: after turn.' in report_for('enter')
            assert 'action: steer.' in report_for('alt-enter')
            assert 'action: interrupt.' in report_for('ctrl-c')
            assert 'action: interrupt.' in report_for('escape')
            live.busy_delivery = lambda: 'next-checkpoint'
            assert 'action: next checkpoint.' in report_for('enter')
            live.submit('queued')
            assert 'action: choose delivery.' in report_for('enter')
            live.buffer.replace('')
            assert 'action: steer oldest queued.' in report_for('alt-enter')
            live.buffer.replace('prompt')

            # Editing a queued entry: choose-save and save, plus Escape -> stop editing.
            live.edit_queue_entry(live.queued_prompts()[0])
            assert 'action: choose save delivery.' in report_for('enter')
            assert 'action: stop editing.' in report_for('escape')
            live.busy_delivery = lambda: 'after-turn'
            assert 'action: save queued edit.' in report_for('enter')
            live.stop_editing()

            # Pending question route.
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(live.questions.ask, question_request())
                await anyio.wait_all_tasks_blocked()
                assert 'action: Enter: answer or follow-up - F2 choices - Ctrl+J newline.' in report_for('enter')
                assert 'action: focus question.' in report_for('f2')
                tasks.cancel_scope.cancel()

            live.feed('ctrl-g')
            await anyio.lowlevel.checkpoint()
            assert live.calibration.test is None
            # Unsupported terminal reports are ignored once calibration closes.
            for char in '\x1b[999u':
                live.keys.dispatch(KeyPress(Keys.Escape if char == '\x1b' else char, char))
            assert live.calibration.test is None
            assert live.notice == ''
            assert live.buffer.text == 'prompt'
            assert 'Unsupported terminal key report' not in '\n'.join(live.frame())
            live.feed('escape')
        assert not live.interrupts.active and live.notice == ''


@pytest.mark.parametrize('end', ['discard', 'search', 'read'])
async def test_a_queue_edit_kept_as_the_draft_folds_in_the_set_aside_composer(end: str) -> None:
    async with editor() as (live, _, _):
        live.buffer.history.append('alpha')
        live.submit('queued')
        (entry,) = live.queued_prompts()
        live.buffer.insert('earlier')
        live.edit_queue_entry(entry)
        live.buffer.replace('edited')
        if end == 'discard':
            live.discard(entry)
        elif end == 'search':
            for key in ('ctrl-r', 'l', 'enter'):
                live.feed(key)
        else:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(live.read)
                await anyio.wait_all_tasks_blocked()
                tasks.cancel_scope.cancel()
        assert live.buffer.text == ('alpha' if end == 'search' else 'edited') + '\nearlier'
        live.buffer.replace('fresh')
        live.feed('enter')
        assert live.buffer.text == ''


@pytest.mark.parametrize(
    ('end', 'expected'),
    [('interrupt', 'earlier'), ('rewind', 'rewound'), ('append', 'earlier\n\nappended')],
)
async def test_ending_a_queue_edit_restores_the_set_aside_composer(end: str, expected: str) -> None:
    async with editor() as (live, _, _):
        live.submit('queued')
        (entry,) = live.queued_prompts()
        live.buffer.insert('earlier')
        earlier = live.buffer
        live.edit_queue_entry(entry)
        live.buffer.replace('edited')
        if end == 'interrupt':
            live.feed('ctrl-c')
        elif end == 'rewind':
            live.restore_draft('rewound')
        else:
            assert live.append_to_draft('appended')
        assert live.buffer is earlier and earlier.text == expected
        live.buffer.replace('fresh')
        live.feed('enter')
        assert live.buffer.text == ''


async def test_a_submission_taken_to_edit_before_the_reader_resumes_does_not_wake_it() -> None:
    async with editor() as (live, _, _):
        received: list[str] = []

        async def read() -> None:
            received.append(await live.read())

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(read)
            await anyio.wait_all_tasks_blocked()
            live.submit('queued')
            live.edit_queue_entry(live.queued_prompts()[0])
            await anyio.wait_all_tasks_blocked()
            assert received == [] and "Editing - won't send while you edit it" in '\n'.join(live.frame())
            live.stop_editing()
        assert received == ['queued']


async def test_discarding_a_queue_edit_keeps_the_walked_composer_draft_in_history() -> None:
    async with editor() as (live, _, _):
        live.submit('queued')
        (entry,) = live.queued_prompts()
        live.buffer.history.append('older prompt')
        live.buffer.insert('unsent draft')
        live.buffer.recall(backwards=True)
        live.edit_queue_entry(entry)
        live.discard(entry)
        assert live.buffer.text == 'queued\nolder prompt'
        assert live.buffer.history[-1] == 'unsent draft'


async def test_answering_a_question_drops_the_draft_suggestions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'notes.md').touch()
    monkeypatch.chdir(tmp_path)
    async with editor() as (live, _, _):
        live.questions.preference = lambda: 'ask'
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            for key in 'look at @no':
                live.feed(key)
            await popup_shows(live, 'notes.md')
            live.feed('enter')
            await anyio.lowlevel.checkpoint()
            live.feed('a')
        assert responses[0].answers[0].custom_answer == 'look at @no'
        assert 'notes.md' not in Text.from_ansi('\n'.join(live.frame())).plain


@pytest.mark.parametrize('height', [6, 8, 10])
async def test_routing_takes_over_a_short_composer(height: int) -> None:
    async with editor() as (live, _, _):
        live.console.size = (80, height)
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.buffer.replace('draft')
            live.feed('enter')
            assert live.questions.routing
            shown = Text.from_ansi('\n'.join(live.frame())).plain
            assert 'a Answer this question' in shown and 'r Remember my choice' in shown
            live.questions.submit(None)
        assert responses[0].cancelled


async def test_routing_keys_wait_below_six_rows() -> None:
    async with editor() as (live, _, _):
        responses: list[AskUserResponse] = []

        async def ask() -> None:
            responses.append(await live.questions.ask(question_request()))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            await anyio.wait_all_tasks_blocked()
            live.buffer.replace('draft')
            live.feed('enter')
            await anyio.lowlevel.checkpoint()
            live.console.size = (80, 5)
            live.feed('a')
            assert not live.questions.routing and not responses
            assert live.notice.startswith('Enlarge the terminal')
            live.questions.submit(None)
        assert responses[0].cancelled


def test_focused_question_footer_fits_a_long_send_label() -> None:
    questions = PromptQuestions(paint=lambda: None, preference=lambda: 'ask', remember=lambda _: None, show=print)
    questions.menu = QuestionMenu(question=question_request().questions[0], position=1, total=1)
    questions.focused = True
    rows = questions.rows(width=50, height=20, send_label='Super+Shift+Enter')
    assert all(visible_length(row) <= 50 for row in rows)


def test_key_test_frame_survives_a_zero_width_terminal() -> None:
    assert KeyTest().frame(width=0, height=5)


async def test_steering_from_the_queue_panel_follows_the_response() -> None:
    async with editor() as (live, _, _):
        live.steer = steered = Steered()
        live.submit('steer me')
        for index in range(60):
            live.output.write(f'line {index}\n')
        live.paint()
        live.feed('pageup')
        assert live.output.view.anchor is not None
        live.feed('f4')
        await anyio.lowlevel.checkpoint()
        live.feed('s')
        assert steered == ['steer me'] and live.queued_prompts() == []
        assert live.output.view.anchor is None
