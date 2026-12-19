"""Keep terminal ownership until a cancelled menu worker has restored its screen."""

import asyncio
import sys
import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar

import anyio
from termflow.tui.keys import Key, parse_key, read_key as _termflow_read_key
from termflow.tui.menu import MenuResult
from termflow.tui.textinput import TextInputResult

from pydantic_ai_pax.ui import telemetry

if TYPE_CHECKING:
    from pydantic_ai_pax.plugins.menus import Dialogs

ResultT = TypeVar('ResultT')

_STD_INPUT_HANDLE = -10
_ENABLE_VIRTUAL_TERMINAL_INPUT = 0x0200
_ESCAPE_TIMEOUT = 0.02
_MAX_ESCAPE_TAIL = 32
_WINDOWS_SCAN_CODES: dict[str, str] = {
    'H': Key.UP,
    'P': Key.DOWN,
    'K': Key.LEFT,
    'M': Key.RIGHT,
    'G': Key.HOME,
    'O': Key.END,
    'I': Key.PAGE_UP,
    'Q': Key.PAGE_DOWN,
    'S': Key.DELETE,
}
_EXTRA_ESCAPE_SEQUENCES: dict[str, str] = {
    '\x1b': Key.ESCAPE,
    '[1;1A': Key.UP,
    '[1;1B': Key.DOWN,
    '[1;1C': Key.RIGHT,
    '[1;1D': Key.LEFT,
    '[1;1H': Key.HOME,
    '[1;1F': Key.END,
    '[27u': Key.ESCAPE,
    '[13u': Key.ENTER,
    '[9u': Key.TAB,
    '[127u': Key.BACKSPACE,
}


class Hold(Protocol):
    """Pause the live panel while a widget owns the terminal."""

    def __call__(self, *, leave_screen: bool) -> AbstractContextManager[None]: ...


def _no_hold(*, leave_screen: bool) -> AbstractContextManager[None]:
    return nullcontext()


@dataclass(frozen=True)
class _NoTerminal:
    command: str
    instead: str | None
    dialogs: 'Dialogs | None'


_STOP: ContextVar[Event | None] = ContextVar('menu_stop', default=None)
_HOLD: ContextVar[Hold] = ContextVar('menu_hold', default=_no_hold)
_NO_TERMINAL: ContextVar[_NoTerminal | None] = ContextVar('menu_no_terminal', default=None)


@contextmanager
def without_terminal(command: str, *, instead: str | None = None, dialogs: 'Dialogs | None' = None) -> Generator[None]:
    """Refuse every terminal menu and prompt `command` opens in this context: there is no terminal to show them.

    A menu would read EOF from stdin and close as if cancelled; the command fails with `require_terminal`'s
    error instead. `instead` names a command that does the same in the web UI. `dialogs` are a remote
    UI's, where a Codex sign-in and `line_input.read_line` ask instead of failing; see `remote_dialogs`.
    """
    token = _NO_TERMINAL.set(_NoTerminal(command=command, instead=instead, dialogs=dialogs))
    try:
        yield
    finally:
        _NO_TERMINAL.reset(token)


def require_terminal(*, instead: str | None = None) -> None:
    """Raise `ValueError` before a terminal menu or prompt opens under `without_terminal`.

    `instead` replaces the alternative `without_terminal` named, for a prompt that knows a better one.
    """
    refused = _NO_TERMINAL.get()
    if refused is None:
        return
    instead = instead or refused.instead
    raise ValueError(
        f'{refused.command} opens a terminal menu or prompt, and this Pax has no terminal: '
        f'enter it in Pax in a terminal{f", or use {instead} in this page" if instead else ""}.'
    )


def remote_dialogs() -> 'Dialogs | None':
    """The remote UI's dialogs to ask through under `without_terminal`; `None` with a terminal or no such UI."""
    refused = _NO_TERMINAL.get()
    return None if refused is None else refused.dialogs


@contextmanager
def holding_output(hold: Hold) -> Generator[None]:
    """Enter `hold` around every menu worker started in this context.

    The live editor sets this to its panel's hold for as long as it is open, so a menu
    gets the screen to itself and output, such as a streaming turn's, waits in the
    transcript until the menu closes. Between workers, what a command prints appears
    as it happens. A full-screen worker takes the panel off the screen, so it does not
    show what was printed before it either: a prompt that must stay under a printed
    login URL is `line_input.read_line`, which paints through the panel inline.
    """
    token = _HOLD.set(hold)
    try:
        yield
    finally:
        _HOLD.reset(token)


def full_terminal() -> AbstractContextManager[None]:
    """Take the live panel off the screen while another process draws on the whole terminal.

    The panel repaints every cell when the block exits. Outside the live editor this does nothing.
    """
    return _HOLD.get()(leave_screen=True)


def worker_stopping() -> bool:
    """Whether the owner has requested that this menu worker release its resources."""
    stop = _STOP.get()
    return stop is not None and stop.is_set()


def _wait_for_char(
    *,
    deadline: float | None,
    stopping: Callable[[], bool],
    kbhit: Callable[[], bool],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> Literal['ready', 'timeout', 'stop']:
    while True:
        if stopping():
            return 'stop'
        if kbhit():
            return 'ready'
        if deadline is not None and clock() >= deadline:
            return 'timeout'
        sleep(0.01)


def _next_escape_char(
    *,
    escape_timeout: float,
    kbhit: Callable[[], bool],
    getwch: Callable[[], str],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> str:
    deadline = clock() + escape_timeout
    while not kbhit():
        if clock() >= deadline:
            return ''
        sleep(0.005)
    return getwch()


def _read_escape_tail(
    *,
    escape_timeout: float,
    kbhit: Callable[[], bool],
    getwch: Callable[[], str],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> str:
    first = _next_escape_char(escape_timeout=escape_timeout, kbhit=kbhit, getwch=getwch, clock=clock, sleep=sleep)
    if not first:
        return ''
    tail = first
    if first == 'O':
        tail += _next_escape_char(escape_timeout=escape_timeout, kbhit=kbhit, getwch=getwch, clock=clock, sleep=sleep)
        return tail
    if first != '[':
        return tail
    while len(tail) < _MAX_ESCAPE_TAIL:
        char = _next_escape_char(escape_timeout=escape_timeout, kbhit=kbhit, getwch=getwch, clock=clock, sleep=sleep)
        if not char:
            break
        tail += char
        if '@' <= char <= '~':
            break
    return tail


def read_windows_key(
    *,
    timeout: float | None = None,
    escape_timeout: float = _ESCAPE_TIMEOUT,
    stopping: Callable[[], bool] = worker_stopping,
    kbhit: Callable[[], bool],
    getwch: Callable[[], str],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    r"""Read one Windows console key, decoding both `msvcrt` scan codes and VT escape sequences.

    Termflow's Windows reader only decodes `\x00`/`\xe0` scan codes and returns `Key.ESCAPE` on any
    `\x1b`. When `ENABLE_VIRTUAL_TERMINAL_INPUT` is left enabled on a Windows console, Down arrives as
    `\x1b[B`, closing the menu and leaking `[B` into the terminal. Reading any pending escape tail
    keeps VT navigation working and swallows unknown CSI/SS3 sequences cleanly.
    """
    deadline = None if timeout is None else clock() + timeout
    while True:
        status = _wait_for_char(deadline=deadline, stopping=stopping, kbhit=kbhit, clock=clock, sleep=sleep)
        if status == 'stop':
            return 'ctrl-c'
        if status == 'timeout':
            return ''
        char = getwch()
        if char in ('\x00', '\xe0'):
            key = _WINDOWS_SCAN_CODES.get(getwch())
        elif char == '\x1b':
            tail = _read_escape_tail(
                escape_timeout=escape_timeout, kbhit=kbhit, getwch=getwch, clock=clock, sleep=sleep
            )
            key = _EXTRA_ESCAPE_SEQUENCES.get(tail) or parse_key(char, tail)
        else:
            key = parse_key(char)
        if key is not None:
            return key


@contextmanager
def _without_vt_input(*, get_mode: Callable[[], int | None], set_mode: Callable[[int], object]) -> Generator[None]:
    """Clear `ENABLE_VIRTUAL_TERMINAL_INPUT` while a Windows menu reads keys, restoring it on exit."""
    mode = get_mode()
    if mode is None or not (mode & _ENABLE_VIRTUAL_TERMINAL_INPUT):
        yield
        return
    set_mode(mode & ~_ENABLE_VIRTUAL_TERMINAL_INPUT)
    try:
        yield
    finally:
        set_mode(mode)


def _windows_console_mode() -> AbstractContextManager[None]:
    # Real Win32 console handle lookup is Windows-only; `_without_vt_input` is tested on every platform.
    if sys.platform == 'win32':  # pragma: no cover
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = wintypes.HANDLE(kernel32.GetStdHandle(_STD_INPUT_HANDLE))

        def get_mode() -> int | None:
            mode = wintypes.DWORD(0)
            return mode.value if kernel32.GetConsoleMode(handle, ctypes.byref(mode)) else None

        def set_mode(value: int) -> None:
            kernel32.SetConsoleMode(handle, wintypes.DWORD(value))

        return _without_vt_input(get_mode=get_mode, set_mode=set_mode)
    return nullcontext()


def _read_key(*, timeout: float = 0.05) -> str:
    # Real Windows console input uses `msvcrt`; `read_windows_key` is tested on every platform.
    if sys.platform == 'win32' and sys.stdin.isatty():  # pragma: no cover
        import msvcrt

        return read_windows_key(timeout=timeout, kbhit=msvcrt.kbhit, getwch=msvcrt.getwch)
    return _termflow_read_key(timeout=timeout)


read_key: Callable[..., str] = _read_key


def menu_key() -> str:
    """Poll cancellation alongside terminal input."""
    if worker_stopping():
        return 'ctrl-c'
    return read_key(timeout=0.05)


async def run_worker(operation: Callable[[], ResultT], *, inline: bool = False) -> ResultT:
    """Request menu exit on cancellation, then join before releasing terminal ownership.

    Every menu opens here, so this is where UI telemetry times it: a `menu {menu}` span named after
    `operation`, noting whether the user cancelled it, but never what they picked or typed.
    `inline` keeps the live panel on screen for a widget that paints through it, like `ask_user`'s.
    Under `without_terminal`, this raises `require_terminal`'s error instead of opening the menu.
    """
    require_terminal()
    stop = Event()
    token = _STOP.set(stop)
    try:
        with (
            _HOLD.get()(leave_screen=not inline),
            nullcontext() if inline else _windows_console_mode(),
            telemetry.span('menu {menu}', menu=telemetry.operation_name(operation)) as span,
        ):
            task = asyncio.create_task(asyncio.to_thread(operation))
            try:
                result = await asyncio.shield(task)
            except asyncio.CancelledError:
                stop.set()
                span.set('closed_by', 'owner')
                with anyio.CancelScope(shield=True):
                    await asyncio.shield(task)
                raise
            _describe(span, result)
            return result
    finally:
        _STOP.reset(token)


def _describe(span: telemetry.UISpan, result: object) -> None:
    """How the menu ended, from its result's shape alone: values can be secrets or prompt text."""
    if isinstance(result, MenuResult | TextInputResult):
        span.set('cancelled', result.cancelled)
    else:
        span.set('result', type(result).__name__)
