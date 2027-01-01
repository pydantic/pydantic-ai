"""End `chat` cleanly on `SIGTERM` and `SIGHUP`, which a closed terminal sends."""

import _thread
import asyncio
import errno
import os
import select
import signal
import sys
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from types import FrameType
from typing import TypeVar

from anyio import CancelScope

from pydantic_ai_pax.plugins import SessionEndReason
from pydantic_ai_pax.ui.prompt.interrupts import wake_on_signals

if sys.platform != 'win32':  # pragma: no branch
    import termios

T = TypeVar('T')

SHUTDOWN_LIMIT = 8.0
"""Seconds from the first signal until the process exits, finished or not.

More than the five seconds one stuck cleanup step may take, such as closing the model, and less than the ten
that `docker stop` waits before it kills.
"""


class Termination:
    """The signal that is ending `chat`, and the work it cancels."""

    def __init__(self) -> None:
        self.signum: int | None = None
        """The first signal received; `None` until one is."""
        self._scope: CancelScope | None = None

    def cancels(self, scope: CancelScope) -> None:
        """Have the signal cancel `scope` from now on, at once if it came already."""
        self._scope = scope
        if self.signum is not None:
            scope.cancel()

    def cancel(self) -> None:
        """Cancel the work, if any runs."""
        if self._scope is not None:
            self._scope.cancel()

    def exit_if_signalled(self) -> None:
        """Raise `SystemExit` with `128 + signal` if a signal came."""
        if self.signum is not None:
            raise SystemExit(128 + self.signum)

    def end_reason(self, reason: SessionEndReason) -> SessionEndReason:
        """Why the session ends: a signal ends it as `/exit` does, else `reason`."""
        return reason if self.signum is None else 'exit'

    def restarts(self, requested: T) -> T | None:
        """`requested`, the restart `/reload` or `/update` asked for; `None` if a signal came as the session closed."""
        return requested if self.signum is None else None


@contextmanager
def end_on_signals() -> Generator[Termination]:
    """Turn `SIGTERM` and `SIGHUP` into a cancellation, then exit with `128 + signal` once the body has cleaned up.

    A signal that is ignored, as `nohup` leaves `SIGHUP`, or that the application handles stays as it is. After the
    first signal, a `SIGTERM` ends the process at once. A repeated `SIGHUP` does not: closing one terminal sends
    several, from the kernel and from the shell. On Windows, and outside the main thread, this does nothing.

    A write to a closed terminal can fail as the body ends. After a signal, a body that raises only such errors
    still exits with `128 + signal`.
    """
    termination = Termination()
    # Windows has no `SIGHUP`, and nothing there sends `SIGTERM`.
    if sys.platform == 'win32':  # pragma: no cover
        yield termination
        return
    if threading.current_thread() is not threading.main_thread():
        yield termination
        return
    loop = asyncio.get_running_loop()
    taken = [signum for signum in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(signum) is signal.SIG_DFL]

    def received(signum: int, frame: FrameType | None) -> None:
        _drop_gone_terminal()
        if termination.signum is not None:
            return
        termination.signum = signum
        if signal.SIGTERM in taken:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
        # Not a `Thread`: starting one takes locks that the code this handler interrupted may hold.
        _thread.start_new_thread(_exit_after, (SHUTDOWN_LIMIT, 128 + signum))
        loop.call_soon_threadsafe(termination.cancel)

    stop_waking = wake_on_signals(loop)
    try:
        for signum in taken:
            signal.signal(signum, received)
        yield termination
    except SystemExit:
        # `/update` raises one to restart Pax, but a signal that came since ends it.
        termination.exit_if_signalled()
        raise
    except BaseException as error:
        # Wrapped, so that `split` judges a lone error and any nesting of groups alike.
        if BaseExceptionGroup('', [error]).split(_is_closed_terminal)[1] is None:
            termination.exit_if_signalled()
        raise
    finally:
        for signum in taken:
            signal.signal(signum, signal.SIG_DFL)
        stop_waking()
    termination.exit_if_signalled()


def _is_closed_terminal(error: BaseException) -> bool:
    """Whether `error` is what reading or writing a terminal that hung up raises."""
    return isinstance(error, OSError) and error.errno == errno.EIO


def _exit_after(seconds: float, status: int) -> None:
    """End the process with `status` after `seconds`, whatever still runs; exiting sooner ends this thread."""
    time.sleep(seconds)
    os._exit(status)


if sys.platform != 'win32':  # pragma: no branch

    def _drop_gone_terminal() -> None:
        """Send standard output and error to nowhere if their terminal is gone, so a failed write stops no cleanup."""
        for fd in (1, 2):
            if _hung_up(fd):
                nowhere = os.open(os.devnull, os.O_WRONLY)
                os.dup2(nowhere, fd)
                os.close(nowhere)

    def _hung_up(fd: int) -> bool:
        """Whether `fd` is a terminal that hung up."""
        try:
            termios.tcgetattr(fd)
        except termios.error as exc:
            return exc.args[0] == errno.EIO
        # The signal can come before the terminal's settings stop being readable, when only a poll tells.
        poll = select.poll()
        # macOS reports nothing for an empty mask, not even `POLLHUP`.
        poll.register(fd, select.POLLHUP)
        return any(event & select.POLLHUP for _, event in poll.poll(0))
