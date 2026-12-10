"""Keyboard hints describe the controls that the active UI actually dispatches."""

import asyncio
from typing import get_args

import anyio
import pytest
from rich.text import Text
from termflow.ansi.utils import visible_length
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInput, TextInputResult

from pydantic_ai_pax.config.input_bindings import KEYBOARD_LABELS, InputAction, InputBindings, KeyboardLabels
from pydantic_ai_pax.plugins.menus import Option
from pydantic_ai_pax.ui.control_hints import (
    CONTROLS,
    ControlHints,
    fit_hints,
    keyboard_hints,
    scrolled_hint,
)
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs
from pydantic_ai_pax.ui.menus.field_menu import Runners
from tests.pax.menu_script import pick, typed
from tests.pax.test_live_prompt import editor
from tests.pax.test_prompt_surface import Screen
from tests.pax.test_task_view import Driver, task


@pytest.mark.parametrize('keyboard', KEYBOARD_LABELS)
@pytest.mark.parametrize('windows', [False, True])
async def test_advertised_composer_bindings_dispatch(keyboard: KeyboardLabels, windows: bool) -> None:
    bindings = InputBindings(send='ctrl-s', steer='alt-s', newline='super-enter', question='alt-a', queue='ctrl-t')
    async with editor() as (live, _, _):
        live.bindings = lambda: bindings
        live.keyboard_labels = lambda: keyboard
        live.ctrl_enter_steers = windows
        for action in get_args(InputAction):
            hint = live.control_hints().hint(action)
            assert hint.label == live.key_label(action)
            for key in hint.keys:
                assert bindings.action(live.effective_key(key)) == action
        steer = (
            ('Ctrl+Return' if keyboard == 'mac' else 'Ctrl+Enter')
            if windows
            else ('Option+S' if keyboard == 'mac' else 'Alt+S')
        )
        assert live.key_label('steer') == steer
        live.feed('paste', 'send this')
        live.feed(live.control_hints().hint('newline').keys[0])
        assert live.buffer.text == 'send this\n'
        live.feed(live.control_hints().hint('send').keys[0])
        assert await live.read() == 'send this'


@pytest.mark.parametrize(('keyboard', 'label'), [('mac', 'Fn+↓'), ('pc', 'PgDn'), ('neutral', 'PgDn/Fn+↓')])
async def test_page_down_hint_moves_one_page_without_jumping_to_latest(keyboard: KeyboardLabels, label: str) -> None:
    async with editor(width=80) as (live, _, _):
        live.keyboard_labels = lambda: keyboard
        live.console.print('\n'.join(f'line {index}' for index in range(100)))
        live.feed('paste', 'keep the draft')
        live.feed('pageup')
        live.feed('pageup')
        await anyio.lowlevel.checkpoint()
        frame = live.output._frame  # pyright: ignore[reportPrivateUsage]
        assert frame is not None
        assert f'{label} page down' in '\n'.join(frame.row_text(row) for row in range(frame.height))
        before = [Text.from_ansi(row).plain for row in live.output.view.window(width=80, height=5)]
        down = ControlHints(context='transcript', keyboard=keyboard).hint('page-down')
        live.feed(down.keys[0])
        after = [Text.from_ansi(row).plain for row in live.output.view.window(width=80, height=5)]
        assert after[-1] == f'line {int(before[-1].removeprefix("line ")) + live.output.page}'
        assert live.output.view.anchor is not None
        assert live.buffer.text == 'keep the draft'
        live.feed(down.keys[0])
        assert live.output.view.anchor is None


@pytest.mark.parametrize('keyboard', KEYBOARD_LABELS)
@pytest.mark.parametrize('width', [0, 1, 2, 3, 8, 17, 18, 20, 30, 80])
def test_scroll_hints_fit_whole_controls(keyboard: KeyboardLabels, width: int) -> None:
    hint = scrolled_hint(width=width, keyboard=keyboard)
    assert visible_length(hint) <= width
    if 'Fn' in hint:
        assert 'Fn+↓' in hint
    if 'Pg' in hint:
        assert 'PgDn' in hint
    assert 'latest' not in hint


def test_fitting_measures_visible_columns_and_keeps_key_and_action_together() -> None:
    assert fit_hints(['界 scroll', 'Esc close'], width=9) == '界 scroll'
    assert fit_hints(['\x1b[31mEsc close\x1b[0m', 'q close'], width=9) == '\x1b[31mEsc close\x1b[0m'
    assert fit_hints(['Fn+↓ page down'], width=12) == ''
    assert ControlHints(context='text', keyboard='mac').footer(('save', 'cancel'), width=11) == 'Return save'
    with pytest.raises(ValueError, match='has no binding'):
        ControlHints(context='text').hint('page-down')
    for control in CONTROLS:
        for context in control.contexts:
            resolved = ControlHints(context=context).hint(control.action)
            assert resolved.keys == control.keys


@pytest.mark.parametrize('keyboard', KEYBOARD_LABELS)
def test_task_hints_follow_state_and_dispatch_advertised_controls(keyboard: KeyboardLabels) -> None:
    running, finished = task('a'), task('b', outcome='ok')
    with keyboard_hints(lambda: keyboard):
        driver = Driver(running, finished)
    assert 'Ctrl+B background' in driver.screen()
    assert 'Ctrl+R resume' not in driver.screen()
    controls = driver.view.controls
    driver.press(controls.hint('task-background').keys[0], controls.hint('task-stop').keys[0])
    assert driver.acts == [('background', 'a', ''), ('stop', 'a', '')]
    driver.press('down')
    assert 'Ctrl+B background' not in driver.screen()
    assert 'Ctrl+R resume' in driver.screen()
    driver.press(controls.hint('task-resume').keys[0])
    assert driver.acts[-1] == ('resume', 'b', '')
    assert not driver.view.app.running


@pytest.mark.parametrize('keyboard', KEYBOARD_LABELS)
async def test_nested_dialogs_inherit_keyboard_in_worker_threads_and_restore_it(keyboard: KeyboardLabels) -> None:
    shown: list[str] = []

    def choose(menu: Menu) -> MenuResult:
        shown.append(menu._footer_hint or '')  # pyright: ignore[reportPrivateUsage]
        return pick('yes')

    def text(widget: TextInput) -> TextInputResult:
        shown.append(widget._footer_hint or '')  # pyright: ignore[reportPrivateUsage]
        return typed('saved')

    runners = Runners(run_choice=choose, run_text=text)
    with keyboard_hints(lambda: keyboard):
        dialogs = TerminalDialogs(runners)
        assert await dialogs.choose(title='Choose', options=[Option(value='yes', label='Yes')]) == 'yes'
        assert await dialogs.text(title='Text') == 'saved'
        nested = await asyncio.to_thread(lambda: ControlHints(context='transcript').hint('page-down').label)
        assert nested == ('Fn+↓' if keyboard == 'mac' else 'PgDn' if keyboard == 'pc' else 'PgDn/Fn+↓')
    enter = 'Return' if keyboard == 'mac' else 'Enter'
    assert shown == [f'{enter} select - Esc back', f'{enter} save - Esc cancel']
    assert ControlHints(context='transcript').hint('page-down').label == 'PgDn/Fn+↓'


def test_tiny_transcript_keeps_its_last_row_when_no_indicator_fits() -> None:
    screen = Screen(width=2, height=6)
    screen.surface.paint(('D',))
    screen.write('a\nb\nc\nd\ne\nf\ng\n')
    screen.surface.scroll(1)
    assert screen.surface.view.anchor is not None
    assert screen.lines() == ['c', 'd', 'e', 'f', 'g', 'D']
    assert not screen.surface._hint_on_transcript  # pyright: ignore[reportPrivateUsage]
