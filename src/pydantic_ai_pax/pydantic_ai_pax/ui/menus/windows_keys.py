"""Decode Windows console keys from `msvcrt`, including VT escape sequences.

Carried in Pax for now to ship the Windows menu fix without an external `termflow-md` PyPI release and dependency
cooldown exemption (all Pax menus route through `menu_worker.menu_key`, while `/tasks` uses `WindowsConsoleIO` via
`ReadConsoleInputW`); upstream consolidation into `termflow-md` is tracked in #18880.
"""

import time
from collections.abc import Callable
from typing import Literal

from termflow.tui.keys import Key, parse_key

# 50 ms is imperceptible for a standalone Escape press while absorbing splits over SSH/RDP/ConPTY
# (termflow's POSIX reader uses 20 ms).
_ESCAPE_TIMEOUT = 0.05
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


def _never_stop() -> bool:
    return False


def _decode_escape(tail: str) -> str | None:
    # Back-to-back Escape presses (`\x1b\x1b` or held Escape) leave only `\x1b` in `tail`;
    # return Escape instead of swallowing them. ESC-prefixed sequences such as `\x1b\x1b[B`
    # (Alt+Down) have non-ESC bytes in `tail` and are swallowed cleanly by `parse_key` so
    # their CSI/SS3 suffix is never left behind in the console buffer.
    if tail and set(tail) == {'\x1b'}:
        return Key.ESCAPE
    return parse_key('\x1b', tail)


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
    tail = ''
    while first == '\x1b' and len(tail) < _MAX_ESCAPE_TAIL:
        tail += first
        first = _next_escape_char(escape_timeout=escape_timeout, kbhit=kbhit, getwch=getwch, clock=clock, sleep=sleep)
        if not first:
            return tail
    tail += first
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
            key = _decode_escape(tail)
        else:
            key = parse_key(char)
        if key is not None:
            return key
