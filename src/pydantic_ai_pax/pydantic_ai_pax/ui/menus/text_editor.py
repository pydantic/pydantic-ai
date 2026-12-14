"""Multi-line text editing in menus: the user's `$VISUAL` or `$EDITOR`, else a built-in editor.

Both run in a menu worker thread between widgets, while the live panel is released, so the editor
owns the terminal. Termflow has no multi-line input, so the built-in editor is a prompt_toolkit text area.
"""

import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol

import anyio
from prompt_toolkit.application import Application
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.widgets import TextArea

from pydantic_ai_pax.ui.menus.menu_worker import worker_stopping

EditorApp = Application[str | None]
"""The built-in editor: its result is the edited text, or `None` when cancelled."""
TextAreaRunner = Callable[[EditorApp], str | None]
BUILT_IN_KEYS = 'Ctrl+S save - Esc cancel'
TERMINATE_GRACE_SECONDS = 1.0
"""How long a stopping editor has to exit after it is terminated, before it is killed."""


_KEEP = re.compile(r""""(?:[^"\\]|\\.)*"|'[^']*'|\\[ \t\r\n"'\\]|\\(?=.)""", re.S)
"""Quoted spans, escapes POSIX honours, or a lone backslash; only the lone one is doubled for Windows."""


class TextEditor(Protocol):
    """Edit `text` under `title`; the result, or `None` when the user cancelled."""

    def __call__(self, text: str, /, *, title: str) -> str | None: ...


def editor_command(*, default: str = '', windows: bool = os.name == 'nt') -> list[str]:
    r"""`$VISUAL`, else `$EDITOR`, else `default`, split as a shell would; empty when none is set.

    On Windows a backslash before an ordinary character is kept, as in `C:\Windows\notepad.exe --wait`, where a shell
    would drop it. Everything else splits as on POSIX. Single-quote a UNC path (`'\\server\share\ed.exe'`): unquoted, its
    leading `\\` is read as an escaped backslash.
    Raises `ValueError` for a value a shell could not split either, such as one with an unclosed quote.
    """
    value = os.environ.get('VISUAL') or os.environ.get('EDITOR') or default
    if windows:
        value = _KEEP.sub(lambda match: '\\\\' if match[0] == '\\' else match[0], value)
    return shlex.split(value)


def launch_editor(command: Sequence[str]) -> int:
    """Clear the screen and run `command` in the terminal, returning its exit code; `OSError` when it cannot start.

    When the menu worker is stopping, the editor is terminated, then killed after `TERMINATE_GRACE_SECONDS`.
    """
    print('\x1b[2J\x1b[H', end='', flush=True, file=sys.__stdout__)
    with subprocess.Popen(list(command)) as process:
        while not worker_stopping():
            with suppress(subprocess.TimeoutExpired):
                return process.wait(timeout=0.05)
        process.terminate()
        try:
            return process.wait(timeout=TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait()


def run_editor(command: Sequence[str], text: str, *, prefix: str, suffix: str) -> str | None:
    """Open `command` on a temporary file holding `text`; what it saved, or `None` when it exited with an error.

    Raises `OSError` when the editor cannot start. The screen is cleared first, so a terminal editor
    does not open over the menu it was started from.
    """
    handle, name = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    path = Path(name)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as file:
            file.write(text)
        if launch_editor([*command, name]) != 0:
            return None
        return path.read_text(encoding='utf-8')
    finally:
        path.unlink(missing_ok=True)


def external_editor() -> list[str] | None:
    """The command `edit_text` opens, or `None` for the built-in editor.

    That is `$VISUAL` or `$EDITOR`, except on Windows, where the built-in editor always opens.
    A value that cannot be split into a command also leaves the built-in editor.
    """
    if sys.platform == 'win32':
        return None
    try:
        return editor_command() or None
    except ValueError:
        return None


def build_text_area(*, title: str, text: str) -> EditorApp:
    """A full-screen editor for `text`. Ctrl+S returns the edited text; Esc and Ctrl+C return `None`."""
    area = TextArea(text=text, multiline=True, scrollbar=True)
    bindings = KeyBindings()

    @bindings.add('c-s')
    def save(event: KeyPressEvent) -> None:
        event.app.exit(result=area.text)

    @bindings.add('escape', eager=True)
    @bindings.add('c-c')
    def cancel(event: KeyPressEvent) -> None:
        event.app.exit(result=None)

    header = Window(FormattedTextControl([('bold', title)]), height=1)
    footer = Window(FormattedTextControl(BUILT_IN_KEYS), height=1, style='reverse')
    return Application(
        layout=Layout(HSplit([header, area, footer]), focused_element=area),
        key_bindings=bindings,
        full_screen=True,
    )


async def cancel_on_stop(app: EditorApp) -> None:
    """Cancel `app` once the menu worker is stopping, unless the user has already closed it."""
    while not worker_stopping():
        await anyio.sleep(0.05)
    if not app.is_done:
        app.exit(result=None)


def run_text_area(app: EditorApp) -> str | None:
    """Show the built-in editor on the terminal, cancelling it when the menu worker is stopping."""

    def watch() -> None:
        app.create_background_task(cancel_on_stop(app))

    return app.run(pre_run=watch)


def edit_text(text: str, *, title: str, run_area: TextAreaRunner = run_text_area) -> str | None:
    """Edit `text` in `external_editor()`, else in the built-in editor; `None` when the user cancelled.

    An editor that cannot start falls back to the built-in editor. One that exits with an error,
    such as Vim's `:cq`, counts as cancelled.
    """
    command = external_editor()
    if command is not None:
        with suppress(OSError):
            return run_editor(command, text, prefix='clai_', suffix='.md')
    return run_area(build_text_area(title=title, text=text))
