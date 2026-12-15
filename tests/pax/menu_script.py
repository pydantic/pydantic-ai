"""Scripted widget runners so menus can be driven without a terminal."""

import time
from collections.abc import Iterator
from contextvars import ContextVar
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from termflow.tui import MenuItem
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.textinput import TextInput, TextInputResult

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.ui.menus import dialogs
from pydantic_ai_pax.ui.menus.field_menu import Runners
from pydantic_ai_pax.ui.menus.menu_worker import worker_stopping

QUIET = Console(file=StringIO())
"""A console for commands whose output a test does not read, such as the shell console `/model add` takes."""


def make_context(tmp_path: Path) -> tuple[CommandContext, list[str]]:
    applied: list[str] = []
    store = SettingsStore(tmp_path / 'config.db')
    context = CommandContext(
        settings=store.load(),
        store=store,
        apply_setting=lambda key, settings: applied.append(key),
    )
    return context, applied


def show_through(monkeypatch: pytest.MonkeyPatch, runners: Runners) -> None:
    """Show terminal dialogs and menus through `runners` for the rest of the test, in every task and thread.

    `use_runners` sets them for one block of one task; a test's fixtures and background loops need them throughout.
    """
    monkeypatch.setattr(dialogs, '_RUNNERS', ContextVar('runners', default=runners))


def pick(value: object) -> MenuResult:
    return MenuResult(item=MenuItem(str(value), value=value))


def typed(text: str) -> TextInputResult:
    return TextInputResult(value=text)


UNTIL_CLOSED = MenuResult(item=MenuItem('until closed'))
"""A choice left open until its worker is told to stop, as a waiting screen is; it then reads as Esc."""


def labels(menu: Menu) -> list[str]:
    """The menu's row labels."""
    return [item.label for item in menu._items]  # pyright: ignore[reportPrivateUsage]


def preview(menu: Menu, item: MenuItem) -> str:
    """What the menu's preview pane shows for `item`."""
    render = menu._preview  # pyright: ignore[reportPrivateUsage]
    assert render is not None
    return render(item)


class Script:
    """Feed scripted results to the runners, in order, and remember what was shown."""

    def __init__(self, lists: list[MenuResult], choices: list[MenuResult], texts: list[TextInputResult]) -> None:
        self._lists: Iterator[MenuResult] = iter(lists)
        self._choices: Iterator[MenuResult] = iter(choices)
        self._texts: Iterator[TextInputResult] = iter(texts)
        self.opened: list[str] = []

    def run_list(self, menu: Menu) -> MenuResult:
        self.opened.append('list')
        return next(self._lists)

    def run_choice(self, menu: Menu) -> MenuResult:
        self.opened.append('choice')
        result = next(self._choices)
        if result is UNTIL_CLOSED:
            while not worker_stopping():
                time.sleep(0.01)
            return MenuResult(cancelled=True)
        return result

    def run_text(self, widget: TextInput) -> TextInputResult:
        self.opened.append('text')
        return next(self._texts)

    @property
    def runners(self) -> Runners:
        return Runners(run_list=self.run_list, run_choice=self.run_choice, run_text=self.run_text)
