"""Windows menu key decoding and console mode protection in `menu_worker`.

Not VCR tests: they drive the local Windows key decoder and console-mode helpers with a scripted console and make no
model or provider request.
"""

from __future__ import annotations

from collections import deque

import pytest
from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.keys import Key

from pydantic_ai_pax.ui.menus import menu_worker


class _FakeConsole:
    """In-memory `kbhit`/`getwch`/clock script with no real sleeps."""

    def __init__(self, chars: str = '', *, arrive_at: dict[int, float] | None = None) -> None:
        self._chars = deque(chars)
        self._arrive_at = arrive_at or {}
        self._index = 0
        self.now = 0.0
        self.sleeps: list[float] = []

    def kbhit(self) -> bool:
        if not self._chars:
            return False
        return self.now >= self._arrive_at.get(self._index, 0.0)

    def getwch(self) -> str:
        self._index += 1
        return self._chars.popleft()

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def read(self, *, timeout: float | None = 0.05, escape_timeout: float = 0.02, stopping: bool = False) -> str:
        return menu_worker.read_windows_key(
            timeout=timeout,
            escape_timeout=escape_timeout,
            stopping=lambda: stopping,
            kbhit=self.kbhit,
            getwch=self.getwch,
            clock=self.clock,
            sleep=self.sleep,
        )


@pytest.mark.parametrize(
    ('chars', 'expected'),
    [
        ('\xe0H', Key.UP),
        ('\xe0P', Key.DOWN),
        ('\xe0K', Key.LEFT),
        ('\xe0M', Key.RIGHT),
        ('\x00G', Key.HOME),
        ('\x00O', Key.END),
        ('\xe0I', Key.PAGE_UP),
        ('\xe0Q', Key.PAGE_DOWN),
        ('\xe0S', Key.DELETE),
        ('\x1b[A', Key.UP),
        ('\x1b[B', Key.DOWN),
        ('\x1b[C', Key.RIGHT),
        ('\x1b[D', Key.LEFT),
        ('\x1b[H', Key.HOME),
        ('\x1b[F', Key.END),
        ('\x1b[3~', Key.DELETE),
        ('\x1b[5~', Key.PAGE_UP),
        ('\x1b[6~', Key.PAGE_DOWN),
        ('\x1bOA', Key.UP),
        ('\x1bOB', Key.DOWN),
        ('\x1b[1;1B', Key.DOWN),
        ('\x1b[27u', Key.ESCAPE),
        ('\x1b[13u', Key.ENTER),
        ('\x1b[9u', Key.TAB),
        ('\x1b[127u', Key.BACKSPACE),
        ('\x1b', Key.ESCAPE),
        ('\x1b\x1b', Key.ESCAPE),
        ('\r', Key.ENTER),
        ('a', 'a'),
    ],
)
def test_read_windows_key_decodes_scan_codes_and_vt_sequences(chars: str, expected: str) -> None:
    console = _FakeConsole(chars)
    assert console.read() == expected
    assert not console.kbhit()


def test_read_windows_key_waits_for_split_vt_escape_burst() -> None:
    console = _FakeConsole('\x1b[B', arrive_at={1: 0.005, 2: 0.01})
    assert console.read() == Key.DOWN
    assert console.sleeps


def test_read_windows_key_swallows_unknown_sequences_and_continues() -> None:
    # Focus-in, SGR mouse, Alt+x, unknown scan code, capped CSI, and C0 unit-sep.
    garbage = '\x1b[I\x1b[<0;12;34M\x1bx\xe0\x01\x1b[' + ('1' * 31) + '\x1f'
    console = _FakeConsole(garbage + '\x1b[B')
    assert console.read(timeout=None) == Key.DOWN
    assert not console.kbhit()

    # Truncated CSI (`\x1b[` with nothing following) is swallowed and times out cleanly.
    truncated = _FakeConsole('\x1b[')
    assert truncated.read(timeout=0.05) == ''


def test_read_windows_key_respects_timeout_and_stop() -> None:
    empty = _FakeConsole('')
    assert empty.read(timeout=0.02) == ''
    assert empty.sleeps

    assert _FakeConsole('\x1b[B').read(stopping=True) == 'ctrl-c'

    # Stopping while polling for a delayed key returns ctrl-c immediately.
    ticks = 0

    def stop_on_second_check() -> bool:
        nonlocal ticks
        ticks += 1
        return ticks >= 2

    delayed = _FakeConsole('')
    assert (
        menu_worker.read_windows_key(
            timeout=1.0,
            stopping=stop_on_second_check,
            kbhit=delayed.kbhit,
            getwch=delayed.getwch,
            clock=delayed.clock,
            sleep=delayed.sleep,
        )
        == 'ctrl-c'
    )


def test_vt_arrow_navigates_termflow_menu_instead_of_exiting() -> None:
    """Reproduces the Windows `[B` failure: Down (`\\x1b[B`) moves selection rather than cancelling."""
    console = _FakeConsole('\x1b[B\r')
    menu = (
        MenuBuilder('Pick')
        .items([MenuItem('First', value='first'), MenuItem('Second', value='second')])
        .key_source(console.read)
        .build()
    )
    result = menu.run()
    assert not result.cancelled
    assert result.item is not None and result.item.value == 'second'
    assert not console.kbhit()


def test_without_vt_input_clears_and_restores_vt_flag() -> None:
    vt = menu_worker._ENABLE_VIRTUAL_TERMINAL_INPUT  # pyright: ignore[reportPrivateUsage]
    calls: list[int] = []
    with menu_worker._without_vt_input(get_mode=lambda: 0x00F7 | vt, set_mode=calls.append):  # pyright: ignore[reportPrivateUsage]
        assert calls == [0x00F7]
    assert calls == [0x00F7, 0x00F7 | vt]

    # When VT input is already off or unavailable, nothing is written.
    calls.clear()
    with menu_worker._without_vt_input(get_mode=lambda: 0x00F7, set_mode=calls.append):  # pyright: ignore[reportPrivateUsage]
        pass
    with menu_worker._without_vt_input(get_mode=lambda: None, set_mode=calls.append):  # pyright: ignore[reportPrivateUsage]
        pass
    assert calls == []


async def test_run_worker_uses_console_mode_only_for_non_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _Mode:
        def __enter__(self) -> None:
            events.append('enter')

        def __exit__(self, *args: object) -> None:
            events.append('exit')

    monkeypatch.setattr(menu_worker, '_windows_console_mode', _Mode)
    assert await menu_worker.run_worker(lambda: 'ok', inline=False) == 'ok'
    assert events == ['enter', 'exit']
    events.clear()
    assert await menu_worker.run_worker(lambda: 'ok', inline=True) == 'ok'
    assert events == []


def test_default_read_key_delegates_to_termflow_when_not_windows_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_key(*, timeout: float) -> str:
        return f'tf:{timeout}'

    monkeypatch.setattr(menu_worker, '_termflow_read_key', fake_read_key)
    monkeypatch.setattr(menu_worker.sys, 'platform', 'linux')
    assert menu_worker._read_key(timeout=0.05) == 'tf:0.05'  # pyright: ignore[reportPrivateUsage]
    with menu_worker._windows_console_mode():  # pyright: ignore[reportPrivateUsage]
        pass
