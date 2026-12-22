"""Run a `!` command on a pseudo-terminal, handing it Pax's terminal once it goes full screen.

A command that sees a terminal behaves as it does in a shell: it can prompt, and a full-screen program
such as `nano`, `vim`, `less`, or `htop` can draw. Its output is captured as with a pipe, without
colours, until the program switches to the alternate screen, as full-screen programs do. From then on
it owns Pax's terminal and nothing more is captured. No list of programs is involved.

POSIX only: Windows has no pseudo-terminal in the standard library, so commands there keep pipes.
"""

import asyncio
import contextlib
import os
import re
import shlex
import sys
from collections.abc import Callable, Generator
from dataclasses import dataclass

from pydantic_ai_pax.ui.menus.menu_worker import full_terminal
from pydantic_ai_pax.ui.prompt.prompt_resize import resize_notifications
from pydantic_ai_pax.ui.prompt.prompt_surface import LEAVE, MODES_OFF

FULL_SCREEN = re.compile(rb'\x1b\[\?(?:1049|1047|47)h')
"""Switching to the alternate screen, the moment a program starts drawing a full screen."""
_SCREEN = re.compile(rb'\x1b\[\?(?:1049|1047|47)([hl])')
"""Entering or leaving the alternate screen."""
_SWITCH_LENGTH = len(b'\x1b[?1049h')

_ESCAPE = re.compile(
    rb'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[PX^_][^\x1b]*\x1b\\|[ -/]*[0-OQ-WYZ\\`-~])'
)
"""Control and colour sequences, which a captured transcript cannot draw."""
_STRING = re.compile(rb'\x1b(?:\][^\x07\x1b]*|[PX^_][^\x1b]*)')
"""An OSC, DCS, or other string sequence before its terminator."""
_MAX_ESCAPE = 4096
_LINE_END = re.compile(rb'\r+\n')
_INTERRUPT = b'\x03'
_DRAIN_GRACE = 0.1

COMMAND_ENVIRONMENT = {'PAGER': 'cat', 'GIT_PAGER': 'cat'}
"""A terminal makes `git log` and friends page; their output is wanted in the transcript instead."""


@dataclass(frozen=True, kw_only=True)
class Terminal:
    """The terminal Pax runs on: the file descriptors keys arrive on and output goes to."""

    input: int = 0
    output: int = 1


def attached_terminal() -> Terminal | None:
    """Pax's terminal, or `None` on Windows or when its input or output is not a terminal."""
    if sys.platform == 'win32' or not (os.isatty(0) and os.isatty(1)):
        return None
    return Terminal()


class TerminalText:
    """Turn terminal output into transcript text: no control sequences, and newline line ends.

    A sequence or line end split across reads is held until the rest arrives.
    """

    def __init__(self) -> None:
        """Start with nothing held."""
        self._held = b''

    def release(self, data: bytes) -> bytes:
        """What an earlier call held back, followed by `data`, now held no longer."""
        data, self._held = self._held + data, b''
        return data

    def feed(self, data: bytes, *, final: bool = False) -> bytes:
        """The text in `data`, after what an earlier call held back."""
        data, self._held = self._held + data, b''
        if not final:
            cut = len(data)
            escape = data.rfind(b'\x1b')
            # The escape of a string's terminator, split from its `\`, leaves the string open.
            opened = data.rfind(b'\x1b', 0, escape)
            if escape == cut - 1 and opened >= 0 and _STRING.fullmatch(data, opened, escape):
                escape = opened
            if escape >= 0 and not _ESCAPE.match(data, escape) and cut - escape < _MAX_ESCAPE:
                cut = escape
            cut = len(data[:cut].rstrip(b'\r'))
            data, self._held = data[:cut], data[cut:]
        # The terminal turns a program's `\r\n` into `\r\r\n`; a stray escape byte is not text.
        return _LINE_END.sub(b'\n', _ESCAPE.sub(b'', data)).replace(b'\x1b', b'')


def _read_keys(fd: int) -> bytes:
    """The keys waiting on `fd`; once it ends or hangs up, it stops being read."""
    try:
        data = os.read(fd, 4096)
    except BlockingIOError:  # A spurious wakeup.
        return b''
    except OSError:  # A hung-up terminal reports `EIO`.
        data = b''
    if not data:
        asyncio.get_running_loop().remove_reader(fd)
    return data


@contextlib.contextmanager
def ctrl_c_as_key(terminal: Terminal, interrupt: Callable[[], object]) -> Generator[None]:
    """Read Ctrl+C as a key that calls `interrupt`, while a command that takes no input runs elsewhere.

    The terminal stays in raw mode, so Ctrl+C never becomes SIGINT. Some SDK clients take SIGINT for
    themselves: the Daytona SDK's socket.io client cancels every task and stops the loop. Other keys
    are dropped, as the command reads none.
    """
    from prompt_toolkit.input.vt100 import raw_mode

    loop = asyncio.get_running_loop()

    def key() -> None:
        if _INTERRUPT in _read_keys(terminal.input):
            interrupt()

    with raw_mode(terminal.input):
        loop.add_reader(terminal.input, key)
        try:
            yield
        finally:
            loop.remove_reader(terminal.input)


def _reads_secret(fd: int) -> bool:
    """Whether the pseudo-terminal reads a line with echo off, as a password prompt does."""
    import termios

    try:
        lflag = termios.tcgetattr(fd)[3]
    except termios.error:  # pragma: no cover -- the command closed its end
        return False
    return bool(lflag & termios.ICANON) and not lflag & termios.ECHO


class PtyRun:
    """One command's pseudo-terminal, and the relay between it and Pax's terminal.

    Until the command goes full screen, its output goes to `capture` and keys go to it, except Ctrl+C,
    which calls `interrupt` so Pax interrupts the command as it does any other. Once it goes full
    screen, `full_terminal()` takes Pax's display off the screen and the relay passes everything through.
    Without `keys`, keys stay with Pax's editor: a command going full screen waits, with `wants_terminal` set, until
    `take_terminal`, and one reading a password gets them only inside `keys_relayed`.
    """

    def __init__(
        self,
        *,
        terminal: Terminal,
        capture: Callable[[bytes], None],
        interrupt: Callable[[], object],
        keys: bool = True,
    ) -> None:
        """Open the pseudo-terminal at the size of Pax's terminal."""
        self.terminal = terminal
        self.capture = capture
        self.interrupt = interrupt
        self.handed_over = False
        self.keys = keys
        self.wants_terminal = asyncio.Event()
        self._held = b''
        """Output from the command's switch to full screen on, until it has the terminal."""
        self._discard = False
        """Whether output is dropped: the command went full screen with no terminal to go to."""
        self._alternate = False
        self._switch = b''
        """The start of a screen switch split across reads."""
        self.leader, self.follower = os.openpty()
        # Keys the command is not reading are dropped rather than blocking Pax.
        os.set_blocking(self.leader, False)
        self.closed = asyncio.Event()
        self._text = TerminalText()
        self._stack = contextlib.ExitStack()
        self._resize()

    def command(self, command: str) -> str:
        """`command` for the system shell, starting by making the pseudo-terminal its controlling terminal.

        The shell runs in a new session, and a session leader opening a terminal takes it as its own.
        Programs that read `/dev/tty`, such as `less` and `sudo`, need that.
        """
        return f'exec 3<>{shlex.quote(os.ttyname(self.follower))} 3>&-\n{command}'

    def start(self) -> None:
        """Relay output, and with `keys` keys too, with Pax's terminal in raw mode so each key reaches the command."""
        loop = self._loop = asyncio.get_running_loop()
        self._close_follower()
        self._stack.enter_context(resize_notifications(self._resize_soon))
        # The terminal may have been resized while the command started, before anything listened.
        self._resize()
        loop.add_reader(self.leader, self._output)
        self._stack.callback(loop.remove_reader, self.leader)
        if self.keys:
            self._relay_keys()

    def _relay_keys(self) -> None:
        self._stack.enter_context(self.keys_relayed())

    @contextlib.contextmanager
    def keys_relayed(self) -> Generator[None]:
        """Send typed keys to the command, with Pax's terminal in raw mode, while still capturing its output."""
        from prompt_toolkit.input.vt100 import raw_mode

        with raw_mode(self.terminal.input):
            self._loop.add_reader(self.terminal.input, self._key)
            try:
                yield
            finally:
                self._loop.remove_reader(self.terminal.input)

    def reading_secret(self) -> bool:
        """Whether the command reads a line with echo off, as a password prompt does."""
        return self.leader >= 0 and _reads_secret(self.leader)

    def discard_screen(self) -> None:
        """Keep reading a full-screen command that cannot have the terminal, dropping its output."""
        self._discard = True
        self._loop.add_reader(self.leader, self._output)

    def take_terminal(self) -> None:
        """Give a command that went full screen Pax's terminal and its keys, once the editor is off the screen."""
        self.keys = True
        self._relay_keys()
        self._hand_over(self._held, 0)
        self._loop.add_reader(self.leader, self._output)

    def pass_through(self, data: bytes) -> None:
        """Write `data` to Pax's terminal as it is."""
        view = memoryview(data)
        while view:
            view = view[os.write(self.terminal.output, view) :]

    async def drain(self) -> None:
        """Wait briefly for the last output; a background job may hold the pseudo-terminal open."""
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.closed.wait(), _DRAIN_GRACE)

    def close(self) -> None:
        """Stop relaying, give Pax's display its screen back, and restore the terminal's modes; once only."""
        if self.leader < 0:
            return
        if not self.handed_over:
            self.capture(self._text.feed(b'', final=True))
        elif self._alternate:
            # The command ended without leaving the alternate screen, as when killed: leave it, and its modes.
            self.pass_through((MODES_OFF + LEAVE).encode())
        self._stack.close()
        self._close_follower()
        os.close(self.leader)
        # A resize the signal already scheduled must not reach whatever reuses the descriptor.
        self.leader = -1

    def _close_follower(self) -> None:
        """Close Pax's copy of the command's end, so the command's exit ends the output."""
        if self.follower >= 0:
            os.close(self.follower)
            self.follower = -1

    def _output(self) -> None:
        try:
            data = os.read(self.leader, 65536)
        # A spurious wakeup.
        except BlockingIOError:  # pragma: lax no cover
            return
        # Linux reports the other end's last close as an error.
        except OSError:  # pragma: lax no cover
            data = b''
        if not data:
            asyncio.get_running_loop().remove_reader(self.leader)
            self.closed.set()
        elif self._discard:
            pass
        elif self.handed_over:
            self._relay(data)
        elif full := FULL_SCREEN.search(data := self._text.release(data)):
            if self.keys:
                self._hand_over(data, full.start())
            else:
                # Captured up to the switch; the rest waits, and nothing more is read, until `take_terminal`.
                self.capture(self._text.feed(data[: full.start()], final=True))
                self._held = data[full.start() :]
                asyncio.get_running_loop().remove_reader(self.leader)
                self.wants_terminal.set()
        else:
            self.capture(self._text.feed(data))

    def _hand_over(self, data: bytes, start: int) -> None:
        self.capture(self._text.feed(data[:start], final=True))
        self.handed_over = True
        self._stack.enter_context(full_terminal())
        self._relay(data[start:])

    def _relay(self, data: bytes) -> None:
        """Pass `data` through, noting whether the command is left on the alternate screen."""
        scanned = self._switch + data
        if switches := _SCREEN.findall(scanned):
            self._alternate = switches[-1] == b'h'
        escape = scanned.rfind(b'\x1b')
        self._switch = scanned[escape:] if escape >= 0 and len(scanned) - escape < _SWITCH_LENGTH else b''
        self.pass_through(data)

    def _key(self) -> None:
        data = _read_keys(self.terminal.input)
        if not self.handed_over and _INTERRUPT in data:
            data = data[: data.index(_INTERRUPT)]
            self.interrupt()
        with contextlib.suppress(OSError):  # The command exited, or is not reading what is typed.
            os.write(self.leader, data)

    def _resize_soon(self) -> None:
        """Resize from the event loop: this runs in a signal handler."""
        self._loop.call_soon_threadsafe(self._resize)

    def _resize(self) -> None:
        """Give the pseudo-terminal Pax's size, which signals the command when it changed."""
        import fcntl
        import termios

        if self.leader < 0:
            return
        with contextlib.suppress(OSError):
            fcntl.ioctl(
                self.leader, termios.TIOCSWINSZ, fcntl.ioctl(self.terminal.output, termios.TIOCGWINSZ, b'\0' * 8)
            )
