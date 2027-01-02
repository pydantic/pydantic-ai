"""The `/plugins` full-screen menu, built on termflow like Code Puppy's menus."""

import asyncio
import textwrap
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass
from typing import Generic, Protocol

from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.menu import Menu, MenuResult
from termflow.tui.terminal import terminal_size

from pydantic_ai_pax.plugins import DepsT, PluginError
from pydantic_ai_pax.plugins.describe import describe
from pydantic_ai_pax.plugins.loader import TURN_NOTICE, PluginEntry, SessionPlugins, plugin_summary
from pydantic_ai_pax.ui.menus.field_menu import SAVE_AND_CLOSE_DETAILS, is_save_and_close, save_and_close_item
from pydantic_ai_pax.ui.menus.frame import pane_width
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.slash_search import slash_search
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.rendering import markdown_style
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text

Apply = Callable[[Coroutine[object, object, object]], None]
_HINT = 'Enter/Space on/off - c configure - r reload - d remove - Esc close'
_UNDIM = '\x1b[22m'
"""Termflow dims row descriptions; the status word cancels that so its colour reads clearly."""
_STATUS_WIDTH = len('failed')


_ROLES = {'on': theme.SUCCESS, 'off': theme.MUTED, 'failed': theme.ERROR, 'idle': theme.WARNING}


def _status(entry: PluginEntry[DepsT]) -> tuple[str, str]:
    """A one-word status and the theme role that colours it; an included plugin's own state, as it is never loaded."""
    word = entry.own_status
    return word, _ROLES[word]


@dataclass(frozen=True)
class Configure:
    """What the menu hands back to open a plugin's settings menu, which needs the screen to itself."""

    name: str


class Redrawable(Protocol):
    """The part of a termflow menu a key handler needs."""

    def replace_items(self, items: Sequence[MenuItem]) -> None:
        """Redraw with new rows."""
        ...


class PluginMenu(Generic[DepsT]):
    """Rows, details, and key actions; `build()` wires them into a termflow menu."""

    def __init__(self, loader: SessionPlugins[DepsT], *, apply: Apply) -> None:
        """`apply` runs a loader coroutine to completion from the menu's thread."""
        self._loader = loader
        self._apply = apply
        self.notice: str | None = None
        self._descriptions: dict[str, str] = {}
        """Read once per plugin, since the panel repaints on every key; reload reads again."""

    def items(self) -> list[MenuItem]:
        """One row per plugin, `●` when loaded, with a coloured status and origin; then Save & close.

        A plugin another loaded plugin includes is a greyed-out row naming that plugin.
        """
        entries = self._loader.entries()
        if not entries:
            hint = f'No plugins. Use /plugins add, or drop a file in {self._loader.plugins_dir}'
            return [MenuItem(terminal_plain_text(hint), disabled=True), save_and_close_item()]
        width = self._name_width()
        rows: list[MenuItem] = []
        for entry in entries:
            if entry.included_in is not None:
                # Greyed out and skipped by the cursor: the plugin that includes it already provides it.
                label = f'○ {terminal_plain_text(entry.name):<{width}}  {"off":<{_STATUS_WIDTH}} {entry.state.removeprefix("included ")}'
                rows.append(MenuItem(terminal_plain_text(label), value=entry.name, disabled=True))
                continue
            word, role = _status(entry)
            status = _UNDIM + theme.paint(f'{word:<{_STATUS_WIDTH}}', role=role)
            rows.append(
                MenuItem(
                    f'{"●" if entry.loaded else "○"} {terminal_plain_text(entry.name):<{width}}',
                    value=entry.name,
                    description=f'{status} {theme.paint(terminal_plain_text(entry.origin), role=theme.MUTED)}',
                )
            )
        return [*rows, save_and_close_item()]

    def details(self, item: MenuItem) -> str:
        """The right-hand panel for the highlighted row."""
        entry = self._find(item)
        if entry is None:
            done = SAVE_AND_CLOSE_DETAILS if is_save_and_close(item) else ''
            return '\n'.join(line for line in (self._notice(), done) if line)
        word, role = _status(entry)
        lines = [
            *self._wrap(entry.name, theme.ACCENT),
            f'{theme.paint(word, role=role)}{theme.paint(terminal_plain_text(f" · {entry.origin}"), role=theme.MUTED)}',
            '',
            *self._description(entry),
            *self._field('source', entry.declaration.factory if entry.path is None else str(entry.path)),
            *self._field('provides', plugin_summary(entry.loaded) if entry.loaded else 'nothing while off'),
            *self._field('settings', self._settings_hint(entry)),
        ]
        if entry.ignored:
            lines += [
                '',
                theme.paint('notice', role=theme.WARNING, bold=True),
                *self._wrap(entry.ignored, theme.WARNING),
            ]
        if entry.error:
            lines += ['', theme.paint('error', role=theme.ERROR, bold=True), *self._wrap(entry.error, theme.ERROR)]
        if self.notice:
            lines += ['', self._notice()]
        if self._loader.in_turn:
            lines += ['', *self._wrap(TURN_NOTICE, theme.MUTED)]
        return '\n'.join(lines)

    def activate(self, menu: Redrawable, item: MenuItem) -> MenuResult | None:
        """Enter: toggle a plugin, like Space, or close on Save & close."""
        return self.close(menu, item) if is_save_and_close(item) else self.toggle(menu, item)

    def toggle(self, menu: Redrawable, item: MenuItem) -> MenuResult | None:
        """Space: enable or disable, saved immediately. Enabling opens the plugin's settings menu, if it has one."""
        entry = self._find(item)
        if entry is not None:
            enabling = entry.loaded is None
            self._run((self._loader.enable if enabling else self._loader.disable)(entry.name))
            if enabling and self.notice is None and self._loader.configurable(entry.name):
                return MenuResult(item=MenuItem(item.label, value=Configure(entry.name)))
        menu.replace_items(self.items())
        return None

    def reload(self, menu: Redrawable, item: MenuItem) -> None:
        """R: re-import and load again."""
        entry = self._find(item)
        if entry is not None:
            self._descriptions.pop(entry.name, None)
            self._run(self._loader.reload(entry.name))
        menu.replace_items(self.items())

    def remove(self, menu: Redrawable, item: MenuItem) -> None:
        """D: unload and forget."""
        entry = self._find(item)
        if entry is not None:
            self._descriptions.pop(entry.name, None)
            self._run(self._loader.remove(entry.name))
        menu.replace_items(self.items())

    def configure(self, menu: Redrawable, item: MenuItem) -> MenuResult | None:
        """C: open the highlighted plugin's settings menu; stay here when it has none."""
        entry = self._find(item)
        if entry is None:
            return None
        if self._loader.configurable(entry.name):
            return MenuResult(item=MenuItem(item.label, value=Configure(entry.name)))
        self.notice = f'{entry.name} has no settings menu.' if entry.loaded else f'Enable {entry.name} to configure it.'
        menu.replace_items(self.items())
        return None

    def close(self, menu: Redrawable, item: MenuItem) -> MenuResult:
        """Q: close; every change was already applied."""
        return MenuResult(item=item)

    def build(self) -> Menu:
        """Wire rows, details, and keys into a termflow menu."""
        builder = (
            MenuBuilder('Plugins')
            .style(markdown_style())
            .items(self.items())
            .list_width(self._list_width())
            .preview(self.details)
        )
        hotkeys = {
            'enter': self.activate,
            ' ': self.toggle,
            'c': self.configure,
            'r': self.reload,
            'd': self.remove,
            'q': self.close,
        }
        return slash_search(builder, footer=_HINT, key_source=menu_key, hotkeys=hotkeys)

    def _name_width(self) -> int:
        return max((len(terminal_plain_text(entry.name)) for entry in self._loader.entries()), default=0)

    def _list_width(self) -> int:
        """Pointer, glyph, name, status, and origin, with a little air before the divider, in at most half the screen."""
        natural = 2 + 2 + self._name_width() + 2 + _STATUS_WIDTH + 1 + 10
        return max(30, min(natural, (terminal_size()[0] - 1) // 2))

    def _pane_width(self) -> int:
        return pane_width(terminal_size()[0], self._list_width())

    def _wrap(self, text: str, role: str) -> list[str]:
        """Wrap long text to the details pane so errors and notices are read, not clipped."""
        return [theme.paint(line, role=role) for line in textwrap.wrap(terminal_plain_text(text), self._pane_width())]

    def _description(self, entry: PluginEntry[DepsT]) -> list[str]:
        """The plugin's docstring summary and a blank line, or nothing when it has none."""
        if entry.name not in self._descriptions:
            self._descriptions[entry.name] = describe(entry.declaration.factory, entry.path)
        text = self._descriptions[entry.name]
        return [*self._wrap(text, theme.SUGAR), ''] if text else []

    def _notice(self) -> str:
        return '\n'.join(self._wrap(self.notice, theme.WARNING)) if self.notice else ''

    def _settings_hint(self, entry: PluginEntry[DepsT]) -> str:
        if self._loader.configurable(entry.name):
            return 'press c to configure'
        return 'none' if entry.loaded else 'turn on to see'

    def _field(self, label: str, value: str) -> list[str]:
        """A labelled value, wrapped under itself to the details pane."""
        first, *rest = textwrap.wrap(terminal_plain_text(value), max(1, self._pane_width() - 9)) or ['']
        return [f'{theme.paint(f"{label:<9}", role=theme.MUTED)}{first}', *(' ' * 9 + line for line in rest)]

    def _find(self, item: MenuItem) -> PluginEntry[DepsT] | None:
        name = item.value
        if not isinstance(name, str):
            return None
        return next((entry for entry in self._loader.entries() if entry.name == name), None)

    def _run(self, action: Coroutine[object, object, object]) -> None:
        self.notice = None
        try:
            self._apply(action)
        except (PluginError, ValueError) as exc:
            self.notice = str(exc)


async def open_plugins_menu(
    loader: SessionPlugins[DepsT], *, run: Callable[[PluginMenu[DepsT]], MenuResult] | None = None
) -> str:
    """Show the menu in a thread; key actions hop back to the event loop to apply.

    A plugin's settings menu opens once this one has closed, and this one reopens after it,
    showing the settings menu's message. Returns those messages.
    """
    loop = asyncio.get_running_loop()

    def apply(action: Coroutine[object, object, object]) -> None:
        asyncio.run_coroutine_threadsafe(action, loop).result()

    menu = PluginMenu(loader, apply=apply)
    messages: list[str] = []
    while True:
        result = await run_worker(lambda: (run or _run_menu)(menu))
        chosen = result.item.value if result.item is not None else None
        if not isinstance(chosen, Configure):
            return '\n'.join(messages)
        try:
            menu.notice = await loader.configure(chosen.name)
        except (PluginError, ValueError) as exc:
            menu.notice = str(exc)
        messages.append(menu.notice)


def _run_menu(menu: PluginMenu[DepsT]) -> MenuResult:  # pragma: no cover -- needs a real terminal.
    return menu.build().run()
