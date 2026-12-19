"""Decode Windows console keys from `msvcrt`, including VT escape sequences."""

import time
from collections.abc import Callable
from typing import Literal

from termflow.tui.keys import Key, parse_key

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


def _never_stop() -> bool:
    return False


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
    stopping: Callable[[], bool] = _never_stop,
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
