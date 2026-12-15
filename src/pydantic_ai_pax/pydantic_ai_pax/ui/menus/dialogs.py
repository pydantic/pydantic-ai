"""`Dialogs` and `SettingsMenu` in the terminal: termflow widgets, one `run_worker` each, under one hold."""

import asyncio
import textwrap
import threading
import warnings
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from functools import partial
from itertools import pairwise

import anyio
from anyio import to_thread
from termflow.ansi import make_link
from termflow.tui import MenuBuilder, MenuItem, PagerBuilder, TextInputBuilder, terminal_size
from termflow.tui.menu import Menu
from termflow.tui.pager import Pager
from termflow.tui.textinput import TextInput

from pydantic_ai.exceptions import PydanticAIDeprecationWarning
from pydantic_ai_pax.plugins.menus import Action, Dialogs, Option, SettingsMenu
from pydantic_ai_pax.ui.control_hints import ControlAction, ControlHints, HintContext
from pydantic_ai_pax.ui.menus.field_menu import TERMINAL, FieldMenu, RowHandlers, Runners, run_flow_async
from pydantic_ai_pax.ui.menus.menu_worker import full_terminal, menu_key, remote_dialogs, run_worker
from pydantic_ai_pax.ui.prompt.prompt_selection import URL, trim_url
from pydantic_ai_pax.ui.rendering.cells import cell_breaks
from pydantic_ai_pax.ui.rendering.rendering import MAX_LINK, markdown_style
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

_REDRAW = 'dialogs:changed'
"""A key no keyboard sends and no handler takes: termflow repaints after it, showing the new text."""


def _footer(context: HintContext, actions: Sequence[ControlAction]) -> str:
    """Fit the dialog's controls to the terminal where its widget opens."""
    # Pager appends a separator and a three-column position (Top, Bot, All or a percentage).
    position = 6 if context == 'pager' else 0
    return ControlHints(context=context).footer(actions, width=terminal_size()[0] - 1 - position)


def _dialog_key(widget: Menu | TextInput | Pager, context: HintContext, actions: Sequence[ControlAction]) -> str:
    """Refit hints after polling input, before termflow repaints a resized widget.

    termflow-md 1.0.0 exposes fixed footer strings, so resize fitting updates its
    `_footer_hint` field. The real-widget resize tests pin this integration.
    """
    key = menu_key()
    widget._footer_hint = _footer(context, actions)  # pyright: ignore[reportPrivateUsage]
    return key


_shown_through: list[tuple[object, Runners]] = []
"""Each open `use_runners` block's own marker and runners, innermost last."""


@contextmanager
def use_runners(runners: Runners) -> Generator[None]:
    """Show terminal dialogs and menus through `runners` within the block: a seam for Pax's own tests.

    It applies in every task and thread, including ones started before the block, as plugins' are. Plugins pass
    a `Dialogs` through `dialogs=` instead.
    """
    block = (object(), runners)  # Its own marker: another block may use equal runners.
    _shown_through.append(block)
    try:
        yield
    finally:
        _shown_through.remove(block)


# TODO(1.0): remove with the module-level `RUNNERS` here and in `plugins.sign_in`.
_RUNNERS_DEPRECATED = 'Module-level `RUNNERS` is deprecated; pass a `Dialogs` through `dialogs=` instead.'


def deprecated_runners(namespace: dict[str, object]) -> Runners | None:
    """Runners a caller assigned to a module's deprecated `RUNNERS`, with a warning."""
    runners = namespace.get('RUNNERS')
    # Undoing a `monkeypatch` of it leaves the terminal's, which `use_runners` must still override.
    if not isinstance(runners, Runners) or runners is TERMINAL:
        return None
    warnings.warn(_RUNNERS_DEPRECATED, PydanticAIDeprecationWarning, stacklevel=3)
    return runners


def runners_attribute(module: str, name: str) -> Runners:
    """A module `__getattr__` for its deprecated `RUNNERS`."""
    if name != 'RUNNERS':
        raise AttributeError(f'module {module!r} has no attribute {name!r}')
    warnings.warn(_RUNNERS_DEPRECATED, PydanticAIDeprecationWarning, stacklevel=3)
    # Its old default, not `current_runners()`: undoing a patch made inside `use_runners` must not pin those runners.
    return TERMINAL


def current_runners() -> Runners:
    """The runners `use_runners` set, else the real terminal's."""
    return deprecated_runners(globals()) or (_shown_through[-1][1] if _shown_through else TERMINAL)


RUNNERS: Runners
"""Deprecated: pass a `Dialogs` through `dialogs=`. Declared only, so reading it goes through `__getattr__`, which warns."""


def __getattr__(name: str) -> Runners:
    return runners_attribute(__name__, name)


class TerminalDialogs:
    """`Dialogs` as full-screen termflow widgets."""

    def __init__(self, runners: Runners | None = None) -> None:
        """`runners` shows the widgets; `None` means `current_runners()`."""
        self._runners = runners or current_runners()

    async def choose(
        self, *, title: str, options: Sequence[Option], current: str | None = None, description: str = ''
    ) -> str | None:
        """A list of `options`, searchable past eight; a description shows beside it."""
        values = [option.value for option in options]
        builder = (
            MenuBuilder(title)
            .style(markdown_style())
            .items(
                [
                    MenuItem(f'{option.label}{" (current)" if option.value == current else ""}', value=option.value)
                    for option in options
                ]
            )
            .searchable(len(options) > 8)
            .initial_index(values.index(current) if current in values else 0)
            .footer_hint(_footer('choice', ('select', 'back')))
            .key_source(lambda: _dialog_key(menu, 'choice', ('select', 'back')))
        )
        details = {option.value: option.description for option in options}
        if description or any(details.values()):
            builder.preview(
                lambda item: '\n\n'.join(text for text in (details.get(item.value, ''), description) if text)
            )
        menu = builder.build()
        result = await run_worker(lambda: self._runners.run_choice(menu))
        if result.cancelled or result.item is None or not isinstance(result.item.value, str):
            return None
        return result.item.value

    async def text(
        self,
        *,
        title: str,
        label: str = 'Value',
        placeholder: str = '',
        initial: str = '',
        secret: bool = False,
        check: Callable[[str], str | None] | None = None,
        description: str = '',
        multiline: bool = False,
    ) -> str | None:
        """A text input that checks non-empty text as you type; `secret` masks it, and `description` sits under the title.

        `multiline` opens `Runners.edit` instead, `$EDITOR` or the built-in editor, on `initial`.
        """
        if multiline:
            return await self._edit(title=title, initial=initial, check=check)
        builder = (
            TextInputBuilder(f'{title}\n\n{description}' if description else title)
            .style(markdown_style())
            .prompt(f'{label}: ')
            .placeholder(placeholder)
            .initial(initial)
            .footer_hint(_footer('text', ('save', 'cancel')))
            .key_source(lambda: _dialog_key(widget, 'text', ('save', 'cancel')))
        )
        if check is not None:
            builder.validator(partial(_checked, check))
        if secret:
            builder.mask()
        widget = builder.build()
        result = await run_worker(lambda: self._runners.run_text(widget))
        if result.cancelled or not isinstance(result.value, str):
            return None
        return result.value.strip()

    async def _edit(self, *, title: str, initial: str, check: Callable[[str], str | None] | None) -> str | None:
        """Edit until `check` accepts the text, reopening it with the reason in the title; `None` when cancelled."""
        text, heading = initial, title
        while True:
            edited = await run_worker(partial(self._runners.edit, text, title=heading))
            if edited is None:
                return None
            text = edited.strip()
            problem = check(text) if check is not None and text else None
            if problem is None:
                return text
            heading = f'{title}: {problem}'

    async def view(self, *, title: str, text: str) -> None:
        """A pager over `text`, wrapped to the terminal, until q or Esc."""
        pager = build_pager(title, text)
        await run_worker(lambda: self._runners.run_pager(pager))

    async def confirm(self, *, title: str, yes: str, no: str, description: str = '') -> bool:
        """Two rows, `no` first; Esc is `no`."""
        builder = (
            MenuBuilder(title)
            .style(markdown_style())
            .items([MenuItem(no, value=False), MenuItem(yes, value=True)])
            .footer_hint(_footer('choice', ('select', 'back')))
            .key_source(lambda: _dialog_key(menu, 'choice', ('select', 'back')))
        )
        if description:
            builder.preview(lambda item: description)
        menu = builder.build()
        result = await run_worker(lambda: self._runners.run_choice(menu))
        return not result.cancelled and result.item is not None and result.item.value is True

    async def wait(
        self, *, title: str, description: str, task: Callable[[Callable[[str], None]], Awaitable[object]]
    ) -> bool:
        """A screen with one Cancel row and `description`, then the latest text `task` shows; it closes when `task` ends."""
        shown: list[str] = []
        changed = threading.Event()

        def show(text: str) -> None:
            shown[:] = [text]
            changed.set()

        def read_key() -> str:
            # Termflow calls this on the menu's own thread every 50 ms, so a repaint here never races a paint.
            if changed.is_set():
                changed.clear()
                screen._footer_hint = _footer('wait', ('cancel',))  # pyright: ignore[reportPrivateUsage]
                return _REDRAW
            return _dialog_key(screen, 'wait', ('cancel',))

        screen = (
            MenuBuilder(title)
            .style(markdown_style())
            .items([MenuItem('Cancel', value=None)])
            .preview(lambda item: _linked('\n\n'.join([description, *shown]), width=preview_width()))
            .footer_hint(_footer('wait', ('cancel',)))
            .key_source(read_key)
            .build()
        )
        running = asyncio.ensure_future(task(show))
        waiting = asyncio.ensure_future(run_worker(lambda: self._runners.run_choice(screen)))
        try:
            await asyncio.wait({running, waiting}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            running.cancel()
            waiting.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(running, waiting, return_exceptions=True)
        # A screen that failed, rather than one the user closed, says why instead of reading as a cancel.
        if not waiting.cancelled() and (failure := waiting.exception()) is not None:
            raise failure
        if running.cancelled():
            return False
        running.result()
        return True


def preview_width() -> int:
    """The width of the preview pane termflow lays out beside a list of its default width.

    This mirrors `Menu._frame` and `layout.two_columns` in termflow-md 1.0.0, which pass the preview no
    width; `test_wait_folds_urls_to_the_pane_termflow_draws` paints a real frame to catch a change.
    """
    columns = max(10, terminal_size()[0] - 1)
    return max(1, columns - max(20, columns // 2) - 3)


def _linked(text: str, *, width: int) -> str:
    """`text` with each URL a terminal hyperlink to all of it; a line with a URL is folded at `width`.

    The preview pane cuts each line at its width, which would also cut off a link's closing escape, so a
    URL too long for one line shows on several, each a link to the whole URL, as Rich prints one.
    """
    lines: list[str] = []
    for line in text.split('\n'):
        urls = [
            (match.start(), match.start() + len(url), url)
            for match in URL.finditer(line)
            if (url := trim_url(match[0])).isprintable() and len(url) <= MAX_LINK
        ]
        if urls:
            bounds = pairwise([0, *cell_breaks(line, width), len(line)])
            lines += [_linked_row(line, start, end, urls) for start, end in bounds]
        else:
            lines.append(line)
    return '\n'.join(lines)


def _linked_row(line: str, start: int, end: int, urls: list[tuple[int, int, str]]) -> str:
    """`line[start:end]`, with the parts of `urls` (start, end, URL) in it linked to their whole URL."""
    row, done = '', start
    for first, last, url in urls:
        label_start, label_end = max(first, start), min(last, end)
        if label_start < label_end:
            row += line[done:label_start] + make_link(url, line[label_start:label_end])
            done = label_end
    return row + line[done:end]


def wrap(text: str, width: int) -> list[str]:
    """`text` wrapped to `width`, keeping its line breaks and blank lines.

    Control characters are made inert: the text can come from a repository's `AGENTS.md` or project file.
    """
    return [
        wrapped
        for line in text.splitlines()
        for wrapped in textwrap.wrap(terminal_text(line, keep='\t'), width) or ['']
    ]


def build_pager(title: str, text: str) -> Pager:
    """A scrollable, read-only view of `text`."""
    pager = (
        PagerBuilder(title)
        .style(markdown_style())
        .reflow(lambda width: wrap(text, width))
        .footer_hint(_footer('pager', ('scroll', 'close')))
        .key_source(lambda: _dialog_key(pager, 'pager', ('scroll', 'close')))
        .build()
    )
    return pager


def _checked(check: Callable[[str], str | None], text: str) -> str | None:
    """Empty text is always accepted: it is how the user says "none"."""
    text = text.strip()
    return check(text) if text else None


def command_dialogs() -> Dialogs:
    """Where a command asks: the web UI's dialogs while it runs the command, else the terminal's."""
    return remote_dialogs() or TerminalDialogs()


async def run_settings_menu(menu: SettingsMenu, runners: Runners | None = None) -> list[str]:
    """Show `menu` until Esc or Save & close, with its actions asking through `TerminalDialogs`; the messages to show.

    The live panel stays off the screen for the whole menu, not only while each widget runs, so
    nothing paints between one dialog and the next, even while an action awaits something.
    """
    runners = runners or current_runners()
    with full_terminal():
        return await _run_menu(menu, runners, TerminalDialogs(runners))


async def _run_menu(menu: SettingsMenu, runners: Runners, dialogs: TerminalDialogs) -> list[str]:
    """One menu's list; a row that opens another menu shows it, then this list again."""

    def acts(action: Action) -> Callable[[], Awaitable[Sequence[str]]]:
        return lambda: action(dialogs)

    async def open_menu(build: Callable[[], SettingsMenu]) -> list[str]:
        # Building it may read files or the keyring, as its rows may.
        return await _run_menu(await to_thread.run_sync(build), runners, dialogs)

    def opens(build: Callable[[], SettingsMenu]) -> Callable[[], Awaitable[Sequence[str]]]:
        return partial(open_menu, build)

    # Building the list reads the rows, which may read the keyring or `/keys`: off the loop, as each step is.
    fields = await to_thread.run_sync(partial(FieldMenu, menu.source, searchable=menu.searchable))
    # Looked up when chosen, so a row an action adds gets its action or menu while this list is still open.
    submenus = RowHandlers(
        menu.source,
        lambda key: acts(menu.actions[key]) if key in menu.actions else opens(menu.menus[key]),
        lambda key: key in menu.actions or key in menu.menus,
    )
    return await run_flow_async(fields, runners, submenus=submenus)
