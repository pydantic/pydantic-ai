"""`!command` on Pax's terminal runs on a pseudo-terminal and hands the terminal to full-screen programs."""

import asyncio
import errno
import io
import os
import signal
import struct
import sys
from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, suppress
from pathlib import Path
from unittest.mock import Mock

import anyio
import pytest
from rich.console import Console

from pydantic_ai.messages import ModelRequestPart, ToolResultSource
from pydantic_ai_pax.cli.bang_lines import BangLine
from pydantic_ai_pax.cli.shell_passthrough import run_shell_command
from pydantic_ai_pax.cli.shell_terminal import PtyRun, Terminal, TerminalText, attached_terminal, ctrl_c_as_key
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.ui.menus.menu_worker import holding_output
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.prompt_surface import LEAVE, MODES_OFF
from tests._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='Windows has no pseudo-terminal')


def _set_size(fd: int, rows: int, columns: int) -> None:
    import fcntl
    import termios

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack('HHHH', rows, columns, 0, 0))


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[int, int]]:
    """A terminal for Pax to run on: the user's end, which the test types into and reads, and Pax's end."""
    user, clai = os.openpty()
    os.set_blocking(user, False)
    _set_size(clai, 30, 100)
    monkeypatch.setattr(
        'pydantic_ai_pax.cli.shell_passthrough.attached_terminal', lambda: Terminal(input=clai, output=clai)
    )
    yield user, clai
    os.close(user)
    os.close(clai)


@pytest.fixture
def user(terminal: tuple[int, int]) -> int:
    return terminal[0]


async def _screen_shows(user: int, needle: bytes, screen: bytearray) -> None:
    """Read what Pax's terminal shows into `screen` until it contains `needle`."""
    with anyio.fail_after(5):
        while needle not in screen:
            try:
                screen.extend(os.read(user, 65536))
            except BlockingIOError:
                await anyio.sleep(0.01)


async def _console_shows(console: io.StringIO, needle: str) -> None:
    with anyio.fail_after(5):
        while needle not in console.getvalue():
            await anyio.sleep(0.01)


def _assert_captured(parts: list[ModelRequestPart], command: str, status: str, stdout: str, stderr: str) -> None:
    [part] = parts
    assert isinstance(part, ShellOutputPart)
    assert (part.command, part.source) == (command, ToolResultSource(tool_name='user_shell'))
    assert part.content == f'{status}\n\nstdout:\n{stdout}\n\nstderr:\n{stderr}'


def _assert_interactive(parts: list[ModelRequestPart], command: str, status: str) -> None:
    [part] = parts
    assert isinstance(part, ShellOutputPart) and part.command == command
    assert part.content == f'{status}\n\nThe command had the terminal, so its output was not captured.'


def _output_text(parts: list[ModelRequestPart]) -> str:
    [part] = parts
    assert isinstance(part, ShellOutputPart)
    return part.content


@contextmanager
def _recorded_hold(events: list[str]) -> Generator[None]:
    @contextmanager
    def hold(*, leave_screen: bool) -> Generator[None]:
        events.append(f'hold leave_screen={leave_screen}')
        yield
        events.append('release')

    with holding_output(hold):
        yield


async def test_output_is_captured_from_a_terminal(terminal: tuple[int, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """The command sees a terminal it controls; colours and terminal line ends do not reach the transcript."""
    import termios

    _, clai = terminal
    cooked = termios.ICANON | termios.ECHO
    assert termios.tcgetattr(clai)[3] & cooked == cooked

    monkeypatch.setenv('PAGER', 'less')
    command = (
        '[ -t 0 ] && [ -t 1 ] && echo tty; : < /dev/tty && echo controlling; printf \'pager=%s\\n\' "$PAGER"; '
        "printf '\\033[31mred\\033[0m\\r\\nline\\n'; printf to-stderr >&2"
    )
    console = io.StringIO()
    parts = await run_shell_command(command, console=Console(file=console), interrupts=Interrupts(), cwd=Path.cwd())
    stdout = 'tty\ncontrolling\npager=cat\nred\nline\n'
    _assert_captured(parts, command, 'Exit code 0', stdout, 'to-stderr')
    # stderr comes through a pipe of its own, not the terminal, so it is shown as it arrives: anywhere in stdout.
    assert stdout in console.getvalue().replace('to-stderr', '')
    assert '\x1b' not in console.getvalue()
    # Pax's terminal was raw while keys went to the command, and has its own modes back.
    assert termios.tcgetattr(clai)[3] & cooked == cooked


async def test_keys_reach_the_command(user: int) -> None:
    command = "printf 'name? '; IFS= read -r name; printf 'hi %s\\n' \"$name\""
    console = io.StringIO()
    task = asyncio.create_task(
        run_shell_command(command, console=Console(file=console), interrupts=Interrupts(), cwd=Path.cwd())
    )
    await _console_shows(console, 'prompt\nname? ')
    os.write(user, b'bob\r')
    parts = await task
    # The pseudo-terminal echoes what was typed, as a terminal does.
    _assert_captured(parts, command, 'Exit code 0', 'name? bob\nhi bob\n', '')


async def test_ctrl_c_interrupts_the_command(
    terminal: tuple[int, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import termios

    user, clai = terminal
    monkeypatch.chdir(tmp_path)
    interrupts = Interrupts()
    console = io.StringIO()
    task = asyncio.create_task(
        run_shell_command(
            ': > ready; exec sleep 30', console=Console(file=console), interrupts=interrupts, cwd=Path.cwd()
        )
    )
    with anyio.fail_after(5):
        while not (tmp_path / 'ready').exists() or termios.tcgetattr(clai)[3] & termios.ICANON:
            await anyio.sleep(0.01)  # pragma: lax no cover -- the shell may already be ready.
    os.write(user, b'\x03')
    with anyio.fail_after(5):
        parts = await task
    assert _output_text(parts).startswith('Interrupted\n')
    assert 'Interrupted (' in console.getvalue()
    assert not interrupts.exit_requested


async def test_full_screen_program_gets_the_terminal(user: int) -> None:
    """Once the command switches to the alternate screen, it owns the terminal and nothing more is saved."""
    command = (
        "printf 'before\\n'; printf '\\033[?1049hFULL'; stty raw -echo; printf READY; IFS= read -r line; stty sane; printf oops >&2; "
        "printf 'got:%s' \"$line\"; printf '\\033[?1049l'; exit 3"
    )
    events: list[str] = []
    console = io.StringIO()
    screen = bytearray()
    with _recorded_hold(events):
        task = asyncio.create_task(
            run_shell_command(command, console=Console(file=console), interrupts=Interrupts(), cwd=Path.cwd())
        )
        await _screen_shows(user, b'\x1b[?1049hFULLREADY', screen)
        assert events == ['hold leave_screen=True']
        os.write(user, b'typed\x03\n')  # Ctrl+C is the program's own key now.
        await _screen_shows(user, b'\x1b[?1049l', screen)
        parts = await task
    # The command's errors reach the screen through their own pipe, in no fixed order with its other
    # output, so they can follow `\x1b[?1049l`. Pax has written them all once the command is done.
    with suppress(BlockingIOError):
        while data := os.read(user, 65536):
            screen.extend(data)  # pragma: lax no cover
    assert events == ['hold leave_screen=True', 'release']
    assert screen.count(b'\x1b[?1049l') == 1  # The program left the alternate screen itself.
    assert b'oops' in screen
    assert b'got:typed\x03' in screen
    _assert_interactive(parts, command, 'Exit code 3')
    shown = console.getvalue().split('saved for the next prompt\n', 1)[1]
    assert shown.startswith('before\n')
    assert 'Full-screen command: only its exit status is saved' in shown
    assert 'Exit code 3 (' in shown
    for hidden in ('FULL', 'got:', 'oops'):
        assert hidden not in shown


async def test_a_line_beside_the_editor_leaves_it_the_keys(terminal: tuple[int, int], tmp_path: Path) -> None:
    """With the editor live, the terminal stays cooked for it, the row shows the output, and `line` stops the command."""
    import termios

    _, clai = terminal
    cooked = termios.ICANON | termios.ECHO
    line = BangLine('cmd', started=0.0)
    console = io.StringIO()
    task = asyncio.create_task(
        run_shell_command(
            "printf '\\033[31mred\\033[0m\\n'; exec sleep 30",
            console=Console(file=console),
            interrupts=Interrupts(),
            cwd=tmp_path,
            line=line,
            released=_unexpected_release,
        )
    )
    await _console_shows(console, 'red\n')
    assert termios.tcgetattr(clai)[3] & cooked == cooked
    assert line.activity == 'red'
    line.cancel()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        assert _output_text(await task).startswith('Interrupted\n')


@asynccontextmanager
async def _unexpected_release() -> AsyncGenerator[bool]:
    raise AssertionError('the command never asked for the terminal')  # pragma: no cover
    yield True  # pragma: no cover


@asynccontextmanager
async def _not_shown() -> AsyncGenerator[bool]:
    yield False


async def test_a_line_going_full_screen_gets_the_terminal_once_the_editor_leaves(
    user: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The switch to full screen wakes the line to hand the terminal over, rather than its next timed check.

    #19307: nothing reads a command that waits for the terminal, so its output drain runs out soon after it exits.
    A handover left to the next check could come after that and never show the screen. With the checks this far
    apart, only the switch can wake the line in time.
    """
    monkeypatch.setattr('pydantic_ai_pax.cli.shell_passthrough._SECRET_POLL', 30.0)
    events: list[str] = []

    @asynccontextmanager
    async def released() -> AsyncGenerator[bool]:
        events.append('editor off')
        yield True
        events.append('editor back')

    command = "printf 'before\\n'; printf '\\033[?1049hFULL'; printf '\\033[?1049l'; exit 3"
    console = io.StringIO()
    screen = bytearray()
    with _recorded_hold(events):
        parts = await run_shell_command(
            command,
            console=Console(file=console),
            interrupts=Interrupts(),
            cwd=Path.cwd(),
            line=BangLine(command, started=0.0),
            released=released,
        )
    await _screen_shows(user, b'\x1b[?1049hFULL\x1b[?1049l', screen)
    assert events == ['editor off', 'hold leave_screen=True', 'release', 'editor back']
    _assert_interactive(parts, command, 'Exit code 3')
    assert 'before\n' in console.getvalue()


async def test_a_password_prompt_beside_the_editor_gets_the_keys_and_keeps_the_output(user: int) -> None:
    """Keys typed at a prompt that turned echo off reach the command, unechoed, while its output is still saved.

    The prompt goes to stderr, so only the terminal's mode, not its output, says a password is read.
    """
    events: list[str] = []
    stepped_aside = anyio.Event()

    @asynccontextmanager
    async def released() -> AsyncGenerator[bool]:
        events.append('editor off')
        stepped_aside.set()
        yield True
        events.append('editor back')

    command = "stty -echo; printf 'Password: ' >&2; IFS= read -r pw; stty echo; printf 'got:%s\\n' \"$pw\"; echo after"
    console = io.StringIO()
    with _recorded_hold(events):
        task = asyncio.create_task(
            run_shell_command(
                command,
                console=Console(file=console),
                interrupts=Interrupts(),
                cwd=Path.cwd(),
                line=BangLine(command, started=0.0),
                released=released,
            )
        )
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await _console_shows(console, 'Password: ')
            await stepped_aside.wait()
        os.write(user, b'hunter2\r')
        parts = await task
    assert events == ['editor off', 'editor back']  # Keys only: no full-screen handover.
    _assert_captured(parts, command, 'Exit code 0', 'got:hunter2\nafter\n', 'Password: ')
    assert 'hunter2' not in console.getvalue().partition('got:')[0]  # Not echoed.


async def test_a_line_whose_session_left_the_terminal_drops_its_screen(user: int, tmp_path: Path) -> None:
    command = "printf '\\033[?1049hFULL'; printf '\\033[?1049l'"
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        parts = await run_shell_command(
            command,
            console=Console(file=io.StringIO()),
            interrupts=Interrupts(),
            cwd=tmp_path,
            line=BangLine(command, started=0.0),
            released=_not_shown,
        )
    assert _output_text(parts).startswith('Exit code 0\n')
    with suppress(BlockingIOError):
        assert b'FULL' not in os.read(user, 65536)


async def test_a_line_that_ends_before_its_screen_is_taken_still_shows_it(
    user: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full-screen program that exits before the line takes the terminal is still shown on it."""
    events: list[str] = []
    ended = anyio.Event()

    @asynccontextmanager
    async def released() -> AsyncGenerator[bool]:
        # The command ends, and its output drain gives up, before the editor steps aside.
        await ended.wait()
        events.append('editor off')
        yield True
        events.append('editor back')

    # The leave arrives in a later chunk, still unread when the line takes the terminal.
    command = "printf '\\033[?1049hFULL'; sleep 0.3; printf '\\033[?1049l'"
    screen = bytearray()
    drain = PtyRun.drain

    async def drained(self: PtyRun) -> None:
        await drain(self)
        ended.set()

    monkeypatch.setattr(PtyRun, 'drain', drained)
    with _recorded_hold(events), anyio.fail_after(READINESS_WAIT_TIMEOUT):
        parts = await run_shell_command(
            command,
            console=Console(file=io.StringIO()),
            interrupts=Interrupts(),
            cwd=Path.cwd(),
            line=BangLine(command, started=0.0),
            released=released,
        )
    await _screen_shows(user, b'\x1b[?1049hFULL\x1b[?1049l', screen)
    assert events == ['editor off', 'hold leave_screen=True', 'release', 'editor back']
    _assert_interactive(parts, command, 'Exit code 0')


async def test_a_password_prompt_that_ends_before_the_keys_free_never_takes_them(
    terminal: tuple[int, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keys freed only after a password-reading command has ended are not taken: there is nothing left to read."""
    ended = anyio.Event()
    drain = PtyRun.drain

    async def drained(self: PtyRun) -> None:
        await drain(self)
        ended.set()

    relay = Mock()
    entered = anyio.Event()

    @asynccontextmanager
    async def released() -> AsyncGenerator[bool]:
        # Another line holds the terminal until the command has ended and drained.
        entered.set()
        await ended.wait()
        yield True

    monkeypatch.setattr(PtyRun, 'drain', drained)
    monkeypatch.setattr(PtyRun, 'keys_relayed', relay)
    command = 'stty -echo; sleep 0.3; stty echo'
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        parts = await run_shell_command(
            command,
            console=Console(file=io.StringIO()),
            interrupts=Interrupts(),
            cwd=tmp_path,
            line=BangLine(command, started=0.0),
            released=released,
        )
    assert entered.is_set()
    relay.assert_not_called()
    assert _output_text(parts).startswith('Exit code 0\n')


async def test_an_ended_line_stops_waiting_for_a_terminal_another_line_holds(user: int) -> None:
    """A command that goes full screen and ends while another line has the terminal finishes without it."""
    held = anyio.Event()

    @asynccontextmanager
    async def busy() -> AsyncGenerator[bool]:
        held.set()
        await anyio.sleep_forever()
        yield True  # pragma: no cover

    command = "printf '\\033[?1049hFULL'; printf '\\033[?1049l'"
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        parts = await run_shell_command(
            command,
            console=Console(file=io.StringIO()),
            interrupts=Interrupts(),
            cwd=Path.cwd(),
            line=BangLine(command, started=0.0),
            released=busy,
        )
    assert held.is_set()
    assert _output_text(parts).startswith('Exit code 0\n')


async def test_a_backgrounded_line_going_full_screen_still_finishes(terminal: tuple[int, int], tmp_path: Path) -> None:
    """With no terminal to take, a backgrounded command's full-screen output is dropped, not left to block it."""
    line = BangLine('cmd', started=0.0, backgrounded=True, echo=False)
    command = "printf 'before\\n'; printf '\\033[?1049h'; head -c 200000 /dev/zero; printf '\\033[?1049l'"
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        parts = await run_shell_command(
            command,
            console=Console(file=io.StringIO()),
            interrupts=Interrupts(),
            cwd=tmp_path,
            line=line,
            released=_unexpected_release,
        )
    assert _output_text(parts).startswith('Exit code 0\n\nstdout:\nbefore\n')


async def test_cancelling_a_full_screen_program_restores_the_terminal(
    user: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    events: list[str] = []
    screen = bytearray()
    with _recorded_hold(events):
        task = asyncio.create_task(
            run_shell_command(
                "printf '\\033[?1049h'; exec sleep 30",
                console=Console(file=io.StringIO()),
                interrupts=Interrupts(),
                cwd=Path.cwd(),
            )
        )
        await _screen_shows(user, b'\x1b[?1049h', screen)
        task.cancel()
        with anyio.fail_after(5), pytest.raises(asyncio.CancelledError):
            await task
    assert events == ['hold leave_screen=True', 'release']


async def test_a_killed_full_screen_program_does_not_leave_the_terminal_on_its_screen(user: int) -> None:
    """A program killed on the alternate screen cannot leave it or turn off its modes, so Pax does."""
    parts = await run_shell_command(
        "printf '\\033[?1049h\\033[?1000hFULL'; kill -9 $$",
        console=Console(file=io.StringIO()),
        interrupts=Interrupts(),
        cwd=Path.cwd(),
    )
    assert len(parts) == 1
    screen = bytearray()
    await _screen_shows(user, b'FULL', screen)
    with suppress(BlockingIOError):
        while data := os.read(user, 65536):
            screen.extend(data)  # pragma: lax no cover
    assert screen.partition(b'FULL')[2] == (MODES_OFF + LEAVE).encode()


async def test_a_screen_switch_split_across_reads_is_seen(terminal: tuple[int, int]) -> None:
    """A program that left the alternate screen in two writes gets no reset of its own."""
    user, clai = terminal
    run = PtyRun(terminal=Terminal(input=clai, output=clai), capture=lambda _: None, interrupt=lambda: None)
    command = os.open(os.ttyname(run.follower), os.O_RDWR | os.O_NOCTTY)
    run.start()
    screen = bytearray()
    try:
        # Each write is relayed before the next, so each arrives as a read of its own.
        written = b''
        for write in (b'\x1b[?1049h', b'\x1b[?10', b'49lDONE'):
            os.write(command, write)
            written += write
            await _screen_shows(user, written, screen)
        run.close()
    finally:
        os.close(command)
    # Whatever `close` wrote reaches the screen before this.
    os.write(clai, b'END')
    await _screen_shows(user, b'END', screen)
    assert screen.endswith(b'\x1b[?1049lDONEEND')


async def test_resizing_reaches_the_command(user: int, tmp_path: Path) -> None:
    """The command runs in the session's directory and sees the terminal's size change."""
    command = "trap 'stty size > resized; exit 0' WINCH; stty size > started; : > ready; while :; do sleep 0.05; done"
    task = asyncio.create_task(
        run_shell_command(command, console=Console(file=io.StringIO()), interrupts=Interrupts(), cwd=tmp_path)
    )
    with anyio.fail_after(5):
        while not (tmp_path / 'ready').exists():
            await anyio.sleep(0.01)  # pragma: lax no cover -- the shell may already be ready.
    assert (tmp_path / 'started').read_text() == '30 100\n'
    # Resize Pax's terminal as a terminal emulator would, and tell Pax as the kernel would.
    _set_size(user, 40, 120)
    os.kill(os.getpid(), signal.SIGWINCH)
    with anyio.fail_after(5):
        parts = await task
    assert _output_text(parts).startswith('Exit code 0\n')
    assert (tmp_path / 'resized').read_text() == '40 120\n'


async def test_a_resize_while_the_command_starts_reaches_it(
    user: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resize after the pseudo-terminal is made but before Pax listens for resizes still reaches the command."""
    started = asyncio.Event()
    start = PtyRun.start

    def resize_then_start(self: PtyRun) -> None:
        # Nothing listens for the terminal's size yet, so no notification can carry this change.
        _set_size(user, 40, 120)
        start(self)
        started.set()

    monkeypatch.setattr(PtyRun, 'start', resize_then_start)
    command = 'while [ ! -f go ]; do sleep 0.01; done; stty size > seen'
    task = asyncio.create_task(
        run_shell_command(command, console=Console(file=io.StringIO()), interrupts=Interrupts(), cwd=tmp_path)
    )
    reached = asyncio.create_task(started.wait())
    await asyncio.wait({reached, task}, return_when=asyncio.FIRST_COMPLETED)
    assert started.is_set(), task
    (tmp_path / 'go').touch()
    assert _output_text(await task).startswith('Exit code 0\n')
    assert (tmp_path / 'seen').read_text() == '40 120\n'


async def test_background_job_cannot_hold_the_command_open(user: int) -> None:
    """A job left running keeps the pseudo-terminal open; Pax stops waiting for its output shortly after."""
    with anyio.fail_after(1.5):
        parts = await run_shell_command(
            'sleep 2 & echo started', console=Console(file=io.StringIO()), interrupts=Interrupts(), cwd=Path.cwd()
        )
    assert _output_text(parts).endswith('stdout:\nstarted\n\n\nstderr:\n')


async def test_spawn_failure_releases_the_pseudo_terminal(user: int) -> None:
    console = io.StringIO()
    parts = await run_shell_command(
        'echo a\x00b', console=Console(file=console), interrupts=Interrupts(), cwd=Path.cwd()
    )
    assert _output_text(parts).startswith('Shell error: embedded null byte\n')


def test_terminal_text_holds_split_sequences() -> None:
    text = TerminalText()
    assert text.feed(b'a\x1b[3') == b'a'
    assert text.feed(b'1mred\r') == b'red'
    assert text.feed(b'\r\nb\x1b]0;title\x07c\x1bPdata\x1b\\d\x1b=e') == b'\nbcde'
    assert text.feed(b'f\x1b') == b'f'
    assert text.feed(b'', final=True) == b''
    assert text.feed(b'\x1b[' + b'1' * 5000) == b'[' + b'1' * 5000  # Too long to be a sequence.


async def test_a_resize_after_close_leaves_a_reused_descriptor_alone(terminal: tuple[int, int]) -> None:
    """A resize the signal scheduled before `close` must not reach what reuses the pseudo-terminal's descriptor."""
    _, clai = terminal
    run = PtyRun(terminal=Terminal(input=clai, output=clai), capture=lambda _: None, interrupt=lambda: None)
    run.start()
    leader = run.leader
    os.kill(os.getpid(), signal.SIGWINCH)
    run.close()
    other, follower = os.openpty()
    os.dup2(other, leader)
    try:
        _set_size(follower, 10, 20)
        await asyncio.sleep(0)
        assert os.get_terminal_size(follower) == os.terminal_size((20, 10))
    finally:
        for fd in {leader, other, follower}:
            os.close(fd)


def test_terminal_text_holds_a_string_split_inside_its_terminator() -> None:
    text = TerminalText()
    assert text.feed(b'a\x1b]0;my title\x1b') == b'a'
    assert text.feed(b'\\b\x1bPdata\x1b') == b'b'
    assert text.feed(b'\\c') == b'c'
    # Only a string's introducer holds back what follows it.
    assert TerminalText().feed(b'a\x1b[3\x1b') == b'a[3'


@pytest.mark.parametrize(
    ('platform', 'tty', 'expected'), [('linux', True, Terminal()), ('linux', False, None), ('win32', True, None)]
)
def test_attached_terminal(
    monkeypatch: pytest.MonkeyPatch, platform: str, tty: bool, expected: Terminal | None
) -> None:
    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(os, 'isatty', lambda fd: tty)  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType]
    assert attached_terminal() == expected


async def test_only_ctrl_c_interrupts_while_keys_are_read_as_keys(
    terminal: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    user, clai = terminal
    interrupted, consumed = anyio.Event(), anyio.Event()
    read = os.read

    def reading(fd: int, size: int) -> bytes:
        data = read(fd, size)
        consumed.set()
        return data

    monkeypatch.setattr(os, 'read', reading)
    with ctrl_c_as_key(Terminal(input=clai, output=clai), interrupted.set):
        os.write(user, b'x')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await consumed.wait()
        assert not interrupted.is_set()  # The command reads no keys, so this one is dropped.
        os.write(user, b'\x03')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await interrupted.wait()


@contextmanager
def _pty_run(terminal: Terminal, interrupt: Callable[[], object]) -> Generator[None]:
    run = PtyRun(terminal=terminal, capture=lambda _: None, interrupt=interrupt)
    run.start()
    try:
        yield
    finally:
        run.close()


@pytest.mark.parametrize('relay', [ctrl_c_as_key, _pty_run])
@pytest.mark.parametrize(
    'end', [b'', OSError(errno.EIO, 'hung up'), BlockingIOError()], ids=['eof', 'hangup', 'spurious-wakeup']
)
async def test_input_stops_being_read_once_it_ends(
    monkeypatch: pytest.MonkeyPatch,
    relay: Callable[[Terminal, Callable[[], object]], AbstractContextManager[None]],
    end: bytes | OSError,
) -> None:
    """Input at its end, or hung up, stops being read rather than waking the event loop on every turn.

    A spurious wakeup leaves it read. Terminal input exchanges nothing with a provider, so VCR has nothing to record.
    """
    write, fd = os.openpty()
    os.write(write, b'x')
    ended = anyio.Event()
    read = os.read

    def reading(source: int, size: int) -> bytes:
        if source != fd:
            return read(source, size)
        ended.set()
        if isinstance(end, OSError):
            raise end
        return end

    monkeypatch.setattr(os, 'read', reading)
    try:
        with relay(Terminal(input=fd, output=fd), lambda: None):
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await ended.wait()
            assert asyncio.get_running_loop().remove_reader(fd) is isinstance(end, BlockingIOError)
    finally:
        os.close(fd)
        os.close(write)
