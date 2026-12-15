"""`Dialogs` in the terminal, and settings menus declared with `Plugin.settings_menu`."""

import asyncio
import io
import re
import sys
import threading
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from functools import partial

import anyio
import pytest
import termflow.tui.menu as menu_module
import termflow.tui.pager as pager_module
import termflow.tui.textinput as textinput_module
from anyio import to_thread
from pydantic import BaseModel
from rich.console import Console
from rich.text import Text
from termflow.ansi import make_link
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.pager import Pager
from termflow.tui.textinput import TextInput, TextInputResult

from pydantic_ai.exceptions import PydanticAIDeprecationWarning
from pydantic_ai_pax.config.input_bindings import KEYBOARD_LABELS, KeyboardLabels
from pydantic_ai_pax.plugins import Plugin, PluginHost, load_plugin
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, Option, SettingsMenu
from pydantic_ai_pax.ui.control_hints import ControlHints, keyboard_hints
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.dialogs import TerminalDialogs, build_pager, run_settings_menu, wrap
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, Runners
from pydantic_ai_pax.ui.menus.menu_worker import holding_output
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.dialog_script import Back, Pick, ScriptedDialogs, Type
from tests.pax.menu_script import UNTIL_CLOSED, Script, labels, pick, preview, show_through, typed

CLOSED = MenuResult(cancelled=True)


def shows(menus: list[Menu], result: MenuResult) -> Runners:
    """Runners that remember each menu and answer `result`."""

    def run(menu: Menu) -> MenuResult:
        menus.append(menu)
        return result

    return Runners(run_list=run, run_choice=run)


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


@pytest.mark.parametrize('widget_kind', ['choice', 'confirm', 'text', 'pager', 'wait'])
async def test_dialog_widgets_refit_their_hints_on_resize_without_consuming_input(
    monkeypatch: pytest.MonkeyPatch, widget_kind: str
) -> None:
    dimensions: list[int] = [24 if widget_kind == 'pager' else 14, 24]
    events = iter([(80, 24), (8, 24)])
    frames: list[tuple[tuple[int, int], str]] = []
    menu_cursors: list[int] = []
    text_values: list[str] = []
    pager_positions: list[int] = []
    output = io.StringIO()

    def size() -> tuple[int, int]:
        return dimensions[0], dimensions[1]

    def read_key() -> str:
        try:
            width, height = next(events)
        except StopIteration:
            return 'q' if widget_kind == 'pager' else 'enter'
        dimensions[:] = [width, height]
        return ''

    monkeypatch.setattr(dialogs, 'menu_key', read_key)
    monkeypatch.setattr(dialogs, 'terminal_size', size)
    monkeypatch.setattr(menu_module, 'terminal_size', size)
    monkeypatch.setattr(textinput_module, 'terminal_size', size)
    monkeypatch.setattr(pager_module, 'terminal_size', size)
    monkeypatch.setattr(sys, 'stdout', output)

    def capture(widget: Menu | TextInput | Pager) -> None:
        widget._output = output  # pyright: ignore[reportPrivateUsage]
        paint = widget._paint  # pyright: ignore[reportPrivateUsage]

        def repaint() -> None:
            paint()
            rendered = Text.from_ansi('\n'.join(widget._frame())).plain  # pyright: ignore[reportPrivateUsage]
            frames.append((size(), rendered))

        widget._paint = repaint  # pyright: ignore[reportPrivateUsage]

    def run_choice(menu: Menu) -> MenuResult:
        capture(menu)
        result = menu._loop()  # pyright: ignore[reportPrivateUsage]
        menu_cursors.append(menu._cursor)  # pyright: ignore[reportPrivateUsage]
        return result

    def run_text(widget: TextInput) -> TextInputResult:
        capture(widget)
        result = widget._loop()  # pyright: ignore[reportPrivateUsage]
        text_values.append(widget.text)
        return result

    def run_pager(pager: Pager) -> None:
        capture(pager)
        pager._top = 2  # pyright: ignore[reportPrivateUsage]
        pager._loop()  # pyright: ignore[reportPrivateUsage]
        pager_positions.append(pager.top)

    terminal = TerminalDialogs(Runners(run_choice=run_choice, run_text=run_text, run_pager=run_pager))
    if widget_kind == 'choice':
        result = await terminal.choose(
            title='Choose', options=[Option(value='a', label='First'), Option(value='b', label='Second')], current='b'
        )
        assert result == 'b'
        assert menu_cursors == [1]
        wide_hint, narrow_words = 'Enter select - Esc back', ('select', 'back')
    elif widget_kind == 'confirm':
        result = await terminal.confirm(title='Confirm?', yes='Yes', no='No')
        assert result is False
        assert menu_cursors == [0]
        wide_hint, narrow_words = 'Enter select - Esc back', ('select', 'back')
    elif widget_kind == 'text':
        result = await terminal.text(title='Name', initial='preserved')
        assert result == 'preserved'
        assert text_values == ['preserved']
        wide_hint, narrow_words = 'Enter save - Esc cancel', ('save', 'cancel')
    elif widget_kind == 'pager':
        await terminal.view(title='Help', text='\n'.join(f'line {index}' for index in range(100)))
        assert pager_positions == [2]
        wide_hint, narrow_words = '↑↓ scroll - q/Esc close', ('q/Esc close',)
    else:

        async def running(show: Callable[[str], None]) -> None:
            show('working')
            await anyio.sleep_forever()

        assert not await terminal.wait(title='Wait', description='Working', task=running)
        assert menu_cursors == [0]
        wide_hint, narrow_words = 'Enter/Esc cancel', ('Enter/Esc',)

    wide_frame = next(frame for dimensions, frame in frames if dimensions == (80, 24))
    narrow_frame = next(frame for dimensions, frame in frames if dimensions == (8, 24))
    assert wide_hint in wide_frame
    if widget_kind == 'pager':
        medium_frame = next(frame for dimensions, frame in frames if dimensions == (24, 24))
        assert '↑↓ scroll' in medium_frame
        assert 'q/Esc clos' not in medium_frame, 'the position indicator must not truncate a control'
    assert all(word not in narrow_frame for word in narrow_words)
    assert ('↑↓' if widget_kind == 'pager' else 'Enter') not in narrow_frame


async def test_choose_marks_the_current_option_and_shows_descriptions() -> None:
    menus: list[Menu] = []
    options = [Option(value='a', label='Apple', description='Red or green.'), Option(value='b', label='Banana')]
    chosen = await TerminalDialogs(shows(menus, pick('b'))).choose(
        title='Fruit', options=options, current='b', description='Pick one to eat.'
    )
    assert chosen == 'b'
    [menu] = menus
    assert labels(menu) == ['Apple', 'Banana (current)']
    assert menu._cursor == 1  # pyright: ignore[reportPrivateUsage]
    assert not menu._searchable  # pyright: ignore[reportPrivateUsage]
    assert preview(menu, menu._items[0]) == 'Red or green.\n\nPick one to eat.'  # pyright: ignore[reportPrivateUsage]
    assert preview(menu, menu._items[1]) == 'Pick one to eat.'  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('result', [CLOSED, MenuResult(item=None)])
async def test_choose_returns_none_when_backed_out(result: MenuResult) -> None:
    menus: list[Menu] = []
    options = [Option(value=str(number), label=str(number)) for number in range(9)]
    assert await TerminalDialogs(shows(menus, result)).choose(title='Number', options=options, current='x') is None
    [menu] = menus
    assert menu._searchable and menu._cursor == 0  # pyright: ignore[reportPrivateUsage]
    assert menu._preview is None, 'nothing to describe'  # pyright: ignore[reportPrivateUsage]


async def test_text_checks_only_non_empty_text_and_masks_secrets() -> None:
    widgets: list[TextInput] = []

    def run_text(widget: TextInput) -> TextInputResult:
        widgets.append(widget)
        return typed('  hunter2  ')

    checked: list[str] = []

    def check(text: str) -> str | None:
        checked.append(text)
        return None if text.startswith('hunter') else 'Not a hunter.'

    typed_text = await TerminalDialogs(Runners(run_text=run_text)).text(
        title='Password',
        label='Token',
        placeholder='Paste it',
        initial='hun',
        secret=True,
        check=check,
        description='Find it at https://example.com.',
    )
    assert typed_text == 'hunter2'
    [widget] = widgets
    assert (widget._prompt, widget._placeholder, widget.text, widget._mask) == ('Token: ', 'Paste it', 'hun', '*')  # pyright: ignore[reportPrivateUsage]
    assert widget._title == 'Password\n\nFind it at https://example.com.'  # pyright: ignore[reportPrivateUsage]
    validator = widget._validator  # pyright: ignore[reportPrivateUsage]
    assert validator is not None
    assert [validator(' x '), validator('   '), validator('hunter')] == ['Not a hunter.', None, None]
    assert checked == ['x', 'hunter']


@pytest.mark.parametrize('result', [TextInputResult(cancelled=True), TextInputResult(value=None)])
async def test_text_returns_none_when_backed_out(result: TextInputResult) -> None:
    widgets: list[TextInput] = []

    def run_text(widget: TextInput) -> TextInputResult:
        widgets.append(widget)
        return result

    assert await TerminalDialogs(Runners(run_text=run_text)).text(title='Name') is None
    [widget] = widgets
    assert (widget._title, widget._prompt, widget._mask, widget._validator) == ('Name', 'Value: ', None, None)  # pyright: ignore[reportPrivateUsage]


async def test_multiline_text_opens_the_editor_until_check_accepts_it() -> None:
    opened: list[tuple[str, str]] = []
    replies = ['  bad\n', ' Two\nlines \n', None]

    def edit(text: str, /, *, title: str) -> str | None:
        opened.append((title, text))
        return replies.pop(0)

    def check(text: str) -> str | None:
        return 'Not that.' if text == 'bad' else None

    terminal = TerminalDialogs(Runners(edit=edit))
    assert await terminal.text(title='Notes', initial='Old', check=check, multiline=True) == 'Two\nlines'
    assert opened == [('Notes', 'Old'), ('Notes: Not that.', 'bad')], 'reopened on what was typed, saying why'
    assert await terminal.text(title='Notes', multiline=True) is None, 'cancelled'


async def test_view_pages_the_text_wrapped_and_disarmed() -> None:
    pagers: list[Pager] = []
    await TerminalDialogs(Runners(run_pager=pagers.append)).view(title='Prompt', text='short\n\n' + 'word ' * 100)
    [pager] = pagers
    assert pager.line_count > 3
    assert build_pager('Prompt', 'x').line_count >= 1
    assert wrap('a\x1b]52;c;x\x07\n\nb', 80) == ['a\\x1b]52;c;x\\x07', '', 'b']


@pytest.mark.parametrize(('result', 'answer'), [(pick(True), True), (pick(False), False), (CLOSED, False)])
async def test_confirm_puts_no_first(result: MenuResult, answer: bool) -> None:
    menus: list[Menu] = []
    confirmed = await TerminalDialogs(shows(menus, result)).confirm(
        title='Replace it?', yes='Replace', no='Keep', description='Others share it.'
    )
    assert confirmed is answer
    [menu] = menus
    assert labels(menu) == ['Keep', 'Replace']
    assert preview(menu, menu._items[0]) == 'Others share it.'  # pyright: ignore[reportPrivateUsage]


async def test_confirm_without_a_description_has_no_preview() -> None:
    menus: list[Menu] = []
    assert await TerminalDialogs(shows(menus, pick(True))).confirm(title='Sure?', yes='Yes', no='No')
    assert menus[0]._preview is None  # pyright: ignore[reportPrivateUsage]


async def test_wait_closes_when_the_task_finishes_and_raises_its_error() -> None:
    script = Script([], [UNTIL_CLOSED, UNTIL_CLOSED], [])

    async def done(show: Callable[[str], None]) -> None:
        show('Code: 1234')

    async def fails(show: Callable[[str], None]) -> None:
        raise ValueError('denied')

    with anyio.fail_after(5):
        assert await TerminalDialogs(script.runners).wait(title='Signing in', description='Finish it.', task=done)
        with pytest.raises(ValueError, match='denied'):
            await TerminalDialogs(script.runners).wait(title='Signing in', description='Finish it.', task=fails)


async def test_cancelling_a_wait_joins_its_screen_before_returning() -> None:
    opened, release = threading.Event(), threading.Event()
    closed: list[bool] = []

    def screen(menu: Menu) -> MenuResult:
        opened.set()
        release.wait(READINESS_WAIT_TIMEOUT)
        closed.append(True)
        return CLOSED

    async def forever(show: Callable[[str], None]) -> None:
        await anyio.sleep_forever()

    async def release_once_blocked() -> None:
        await anyio.wait_all_tasks_blocked()
        release.set()

    wait = partial(
        TerminalDialogs(Runners(run_choice=screen)).wait, title='Signing in', description='Finish it.', task=forever
    )
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as outer:
            async with anyio.create_task_group() as group:
                group.start_soon(wait)
                assert await to_thread.run_sync(opened.wait, READINESS_WAIT_TIMEOUT), 'the screen never opened'
                group.cancel_scope.cancel()
                outer.start_soon(release_once_blocked)
            joined = closed == [True]
            release.set()
            assert joined, 'the screen still owned the terminal'


async def test_wait_raises_when_its_screen_fails_rather_than_reading_as_a_cancel() -> None:
    def broken(menu: Menu) -> MenuResult:
        raise OSError('no terminal')

    async def forever(show: Callable[[str], None]) -> None:
        await anyio.sleep_forever()

    with anyio.fail_after(5), pytest.raises(OSError, match='no terminal'):
        await TerminalDialogs(Runners(run_choice=broken)).wait(
            title='Signing in', description='Finish it.', task=forever
        )


async def test_wait_links_each_url_and_folds_one_too_long_for_the_pane(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pane cuts long lines, which would drop a link's closing escape, so such a URL is folded, as Rich does."""
    monkeypatch.setattr(dialogs, 'terminal_size', lambda: (81, 24))  # An 80-column frame: a 37-column preview.
    short = 'https://example.test/device?code=ABCD'
    long = 'https://example.test/authorize?' + 'x' * 60
    huge = 'https://example.test/' + 'y' * 2048  # Too long to repeat on every row, so left as it was.
    escaped = 'https://example.test/\x1b[31m'  # Never a link target.
    shown = threading.Event()
    previews: list[str] = []

    def run_choice(menu: Menu) -> MenuResult:
        assert shown.wait(timeout=READINESS_WAIT_TIMEOUT)
        previews.append(preview(menu, menu._items[0]))  # pyright: ignore[reportPrivateUsage]
        return CLOSED

    async def task(show: Callable[[str], None]) -> None:
        show(f'{short}\n\nOpen {long} now\nIf no browser opened, enter the code {short}\n{huge}\n{escaped}')
        shown.set()
        await anyio.sleep_forever()

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert not await TerminalDialogs(Runners(run_choice=run_choice)).wait(
            title='Signing in', description='Finish it.', task=task
        )
    assert previews[0].splitlines() == [
        'Finish it.',
        '',
        make_link(short, short),
        '',
        f'Open {make_link(long, long[:32])}',
        make_link(long, long[32:69]),
        f'{make_link(long, long[69:])} now',
        'If no browser opened, enter the code ',
        make_link(short, short),
        huge,
        escaped,
    ]


@pytest.mark.parametrize('columns', [81, 200])
@pytest.mark.parametrize(
    ('prefix', 'query'),
    [
        ('Open', 'x' * 300),
        ('你好世界 open', 'x' * 300),
        ('Open', '你' * 150),  # A double-width character straddles each fold.
    ],
)
async def test_wait_folds_urls_to_the_pane_termflow_draws(
    monkeypatch: pytest.MonkeyPatch, columns: int, prefix: str, query: str
) -> None:
    """Termflow cuts a row wider than its pane, closing escape and all, so each folded row must fit the cells it draws."""
    monkeypatch.setattr(dialogs, 'terminal_size', lambda: (columns, 60))
    url = 'https://example.test/authorize?' + query
    shown = threading.Event()
    frames: list[list[str]] = []

    def run_choice(menu: Menu) -> MenuResult:
        assert shown.wait(timeout=READINESS_WAIT_TIMEOUT)
        menu._size = lambda: (columns, 60)  # pyright: ignore[reportPrivateUsage]
        frames.append(menu._frame())  # pyright: ignore[reportPrivateUsage]
        return CLOSED

    async def task(show: Callable[[str], None]) -> None:
        show(f'{prefix} {url}.')
        shown.set()
        await anyio.sleep_forever()

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await TerminalDialogs(Runners(run_choice=run_choice)).wait(title='Signing in', description='', task=task)
    rows = [row for row in frames[0] if '\x1b]8;' in row]
    assert len(rows) > 1
    for row in rows:
        assert re.findall(r'\x1b\]8;[^\x1b]*\x1b\\', row)[-1] == '\x1b]8;;\x1b\\', 'the row closes its link'
    labels = [re.findall(r'\x1b\]8;;[^\x1b]+\x1b\\(.*?)\x1b\]8;;\x1b\\', row) for row in rows]
    assert ''.join(label for row in labels for label in row) == url, 'all of the URL shows, without the full stop'


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class Fields:
    """One row, `name`, kept in memory."""

    title = 'Sample settings'

    def __init__(self) -> None:
        self.value = 'ada'
        self.read_on_loop: list[bool] = []

    def rows(self) -> Sequence[FieldRow]:
        self.read_on_loop.append(_on_loop())
        return (
            FieldRow(key='name', label='Name', description='Who.', default='ada'),
            FieldRow(key='token', label='Token', description='A /keys entry.', default='(not set)'),
        )

    def current(self, row: FieldRow) -> str:
        return self.value if row.key == 'name' else '(not set)'

    def problem(self, row: FieldRow, text: str) -> str | None:
        return None

    def apply(self, row: FieldRow, raw: str) -> str:
        self.value = raw
        return f'Saved {row.label}.'

    def reset(self, row: FieldRow) -> str:
        self.value = 'ada'
        return f'Reset {row.label}.'


async def test_settings_menu_runs_actions_with_terminal_dialogs_under_one_hold() -> None:
    held: list[str] = []

    @contextmanager
    def hold(*, leave_screen: bool) -> Generator[None]:
        held.append(f'hold leave_screen={leave_screen}')
        yield
        held.append('release')

    asked: list[Dialogs] = []

    async def pick_token(dialogs: Dialogs) -> Sequence[str]:
        asked.append(dialogs)
        return ['Picked a token.'] if await dialogs.confirm(title='Use it?', yes='Use', no='Skip') else []

    fields = Fields()
    menu = SettingsMenu(source=fields, actions={'token': pick_token}, searchable=False)
    script = Script([pick('name'), pick('token'), CLOSED], [pick(True)], [typed('grace')])
    with holding_output(hold):
        messages = await run_settings_menu(menu, script.runners)
    assert messages == ['Saved Name.', 'Picked a token.']
    # The rows may read the keyring or `/keys`, so the terminal menu never reads them on the event loop.
    assert fields.read_on_loop and not any(fields.read_on_loop)
    assert fields.value == 'grace'
    [name, _] = fields.rows()
    assert (fields.problem(name, 'x'), fields.reset(name), fields.value) == (None, 'Reset Name.', 'ada')
    assert [type(dialog) for dialog in asked] == [TerminalDialogs]
    assert script.opened == ['list', 'text', 'list', 'choice', 'list']
    # The outer hold spans the whole menu; each widget's own hold nests inside it.
    assert held[0] == 'hold leave_screen=True' and held[-1] == 'release'
    assert held.count('release') == len(script.opened) + 1


class Settings(BaseModel):
    name: str = 'ada'


class Declared(Plugin[Settings]):
    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=Fields())


class Bare(Plugin[Settings]):
    pass


def plugin(cls: type[Plugin[Settings]], *, terminal: bool) -> Plugin[BaseModel]:
    console = Console(file=io.StringIO(), force_terminal=terminal)
    return load_plugin(cls, PluginHost[None](name='sample', console=console, settings={})).plugin


async def test_the_deprecated_runners_global_still_shows_terminal_dialogs() -> None:
    """Pins the deprecated `RUNNERS` read and assign path in-process; no model request is involved, so no cassette."""
    with pytest.warns(
        PydanticAIDeprecationWarning, match='Module-level `RUNNERS` is deprecated; pass a `Dialogs` through `dialogs=`'
    ):
        assert dialogs.RUNNERS is TERMINAL
    dialogs.RUNNERS = Script([], [pick(True)], []).runners
    try:
        with pytest.warns(
            PydanticAIDeprecationWarning,
            match='Module-level `RUNNERS` is deprecated; pass a `Dialogs` through `dialogs=`',
        ):
            assert await TerminalDialogs().confirm(title='Go?', yes='Go', no='Stay')
    finally:
        del dialogs.RUNNERS
    assert dialogs.current_runners() is TERMINAL


def test_nested_use_runners_blocks_with_equal_runners_unwind_in_order() -> None:
    """Pins the internal runners seam in-process; no model request is involved, so no cassette."""
    outer, inner = Runners(), Runners()
    assert outer == inner
    with dialogs.use_runners(outer):
        with dialogs.use_runners(inner):
            assert dialogs.current_runners() is inner
        assert dialogs.current_runners() is outer
    assert dialogs.current_runners() is TERMINAL


async def test_use_runners_reaches_tasks_and_threads_started_before_it() -> None:
    """Pins the internal runners seam across tasks and threads; no model request is involved, so no cassette."""
    scripted = Script([], [], []).runners
    entered, seen, task_done = threading.Event(), list[Runners](), anyio.Event()

    def in_a_thread() -> None:
        entered.wait(READINESS_WAIT_TIMEOUT)
        seen.append(dialogs.current_runners())

    async def in_a_task() -> None:
        await to_thread.run_sync(entered.wait, READINESS_WAIT_TIMEOUT)
        seen.append(dialogs.current_runners())
        task_done.set()

    thread = threading.Thread(target=in_a_thread)
    thread.start()
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(in_a_task)
        await anyio.sleep(0)
        with dialogs.use_runners(scripted):
            entered.set()
            await to_thread.run_sync(thread.join)
            await task_done.wait()
    assert seen == [scripted, scripted]


def test_a_runners_patch_undone_inside_use_runners_leaves_the_terminal() -> None:
    """Pins restoring the deprecated `RUNNERS` in-process; no model request is involved, so no cassette."""
    # pytest's `monkeypatch` deletes the attribute on undo; code that saves and restores it reads it first.
    with dialogs.use_runners(Script([], [], []).runners), pytest.warns(PydanticAIDeprecationWarning):
        saved = dialogs.RUNNERS
        dialogs.RUNNERS = Script([], [], []).runners
        dialogs.RUNNERS = saved
    try:
        assert dialogs.current_runners() is TERMINAL
    finally:
        del dialogs.RUNNERS


async def test_an_undone_runners_patch_leaves_use_runners_in_charge() -> None:
    """Pins the deprecated `RUNNERS` default in-process; no model request is involved, so no cassette."""
    dialogs.RUNNERS = TERMINAL  # What undoing an old `RUNNERS` patch leaves.
    scripted = Script([], [], []).runners
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with dialogs.use_runners(scripted):
                assert dialogs.current_runners() is scripted
    finally:
        del dialogs.RUNNERS


async def test_a_declared_menu_is_what_configure_shows(monkeypatch: pytest.MonkeyPatch) -> None:
    declared = plugin(Declared, terminal=True)
    assert declared.settings_menu() is not None
    show_through(Script([pick('name'), CLOSED], [], [typed('grace')]).runners)
    assert await declared.configure() == 'Saved Name.'
    show_through(Script([CLOSED], [], []).runners)
    assert await declared.configure() == 'Sample settings: nothing changed.'


async def test_a_declared_menu_needs_a_terminal_to_configure_there() -> None:
    assert await plugin(Declared, terminal=False).configure() == (
        'Configure Sample settings from a terminal: /plugins configure sample'
    )


async def test_without_a_menu_there_is_nothing_to_configure() -> None:
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'`Custom` overrides `Plugin.configure\(\)`.*declare the menu with `settings_menu\(\)` instead',
    ):

        class Custom(Plugin[Settings]):
            async def configure(self) -> str:
                return 'custom'

    custom, bare = plugin(Custom, terminal=True), plugin(Bare, terminal=True)
    assert custom.settings_menu() is None
    assert await custom.configure() == 'custom'
    assert bare.settings_menu() is None
    with pytest.raises(NotImplementedError, match='has no settings menu'):
        await bare.configure()


async def test_scripted_dialogs_refuse_answers_the_terminal_could_not_give() -> None:
    options = [Option(value='a', label='Apple')]
    with pytest.raises(AssertionError, match="no answer left for choose 'Fruit'"):
        await ScriptedDialogs([]).choose(title='Fruit', options=options)
    with pytest.raises(AssertionError, match="cannot answer choose 'Fruit'"):
        await ScriptedDialogs([Type(text='a')]).choose(title='Fruit', options=options)
    with pytest.raises(AssertionError, match="'b' is not offered in 'Fruit'"):
        await ScriptedDialogs([Pick(value='b')]).choose(title='Fruit', options=options)
    with pytest.raises(AssertionError, match=r"'Name' would not accept 'x': Too short\."):
        await ScriptedDialogs([Type(text=' x ')]).text(title='Name', check=lambda text: 'Too short.')


async def test_backing_out_of_a_scripted_wait_cancels_the_task_once_it_shows_something() -> None:
    async def quiet(show: Callable[[str], None]) -> None:
        pass

    async def fails(show: Callable[[str], None]) -> None:
        raise ValueError('denied')

    async def hangs(show: Callable[[str], None]) -> None:
        show('Code: 1234')
        await anyio.sleep_forever()

    dialogs = ScriptedDialogs([Back(), Back(), Back()])
    assert await dialogs.wait(title='Signing in', description='Finish it.', task=quiet), 'it ended first'
    with pytest.raises(ValueError, match='denied'):
        await dialogs.wait(title='Signing in', description='Finish it.', task=fails)
    with anyio.fail_after(5):
        assert not await dialogs.wait(title='Signing in', description='Finish it.', task=hangs)
    assert [asked.shown for asked in dialogs.asked] == [[], [], ['Code: 1234']]
