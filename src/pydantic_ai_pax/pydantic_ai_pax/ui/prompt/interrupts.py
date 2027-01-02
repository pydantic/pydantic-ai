"""Separate terminal interrupts from cancellation of the application task."""

import asyncio
import contextlib
import signal
import socket
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import FrameType
from typing import Literal, TypeAlias

import anyio

CancelStage: TypeAlias = Literal['saving turn', 'closing model', 'stopping tasks']
"""The cleanup step a cancelled turn waits on, which the rule and `Status.activity` name."""

InterruptStage: TypeAlias = CancelStage | Literal['']
"""A `CancelStage`, or `''` while a stopping operation has named none yet."""

STILL_INTERRUPTING = 'Still interrupting'
"""How the notice for a repeat Esc during cleanup starts, so it can be told apart and cleared."""

SHUTDOWN_LIMIT = 8.0
"""Seconds from the first signal until the process exits, finished or not.

More than the five seconds one stuck cleanup step may take, such as closing the model, and less than the ten
that `docker stop` waits before it kills.

With no signal, once a repaint finds the terminal gone, it is also how long `Interrupts.run` waits for a cancelled
operation to clean up.
"""


async def _wait_out_cleanup(task: asyncio.Task[None], *, terminal_gone: asyncio.Event) -> None:
    """Wait for the cleanup of the cancelled `task`, until `SHUTDOWN_LIMIT` seconds after `terminal_gone` is set.

    It does not cancel `task` again, which would pierce a shield it holds. The shield here stops anyio re-cancelling
    this wait on every await; a plain `Task.cancel` still lands and is absorbed.
    """
    loop = asyncio.get_running_loop()
    deadline: float | None = None
    with anyio.CancelScope(shield=True):
        gone = asyncio.create_task(terminal_gone.wait())
        while not task.done():
            if deadline is None and terminal_gone.is_set():
                deadline = loop.time() + SHUTDOWN_LIMIT
            if deadline is not None and loop.time() >= deadline:
                break
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait(
                    {task, gone} if deadline is None else {task},
                    timeout=None if deadline is None else deadline - loop.time(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
        gone.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await gone


class Interrupts:
    """Cancel one operation, or request exit on a second press within two seconds."""

    def __init__(self, *, signals: bool = True, clock: Callable[[], float] = time.monotonic) -> None:
        """Use a monotonic clock so wall-clock changes cannot alter the window.

        With `signals`, as for the session the terminal shows, Ctrl+C cancels the operation `run` awaits.
        Other sessions leave the process's Ctrl+C handler alone, so overlapping runs cannot restore each
        other's, and are cancelled with `cancel` only.
        """
        self.signals = signals
        self._clock = clock
        self.on_change: Callable[[], None] | None = None
        """Called when the newest operation's interrupting state or cleanup stage changes."""
        self._last: float | None = None
        self.exit_requested = False
        self.terminal_gone = asyncio.Event()
        """Set once a repaint finds the terminal closed, so no key can cancel a stuck cleanup again."""
        self.last_hold = True
        """Whether the operation `run` last returned `False` for was cancelled to hold the session's wake-ups.

        Ctrl+C, Esc and a plain `cancel` hold; `cancel(hold=False)` does not, unless another cancel of it holds.
        """
        self._runs: list[_Run] = []
        """Operations `run` awaits now, newest last.

        Runs can end in any order; the newest still running is the one `cancel`, `elapsed` and `focus` act on.
        """

    def press(self) -> bool:
        """Share the double-press window between running and input modes."""
        now = self._clock()
        self.exit_requested = self._last is not None and now - self._last <= 2
        self._last = now
        return self.exit_requested

    @property
    def active(self) -> bool:
        """Whether an operation currently accepts editor cancellation."""
        return bool(self._runs)

    @property
    def visible(self) -> bool:
        """Whether the newest active operation shows the working/interrupting rule."""
        return bool(self._runs) and self._runs[-1].visible

    @property
    def interrupting(self) -> bool:
        """Whether the newest active operation has been interrupted and is finishing cleanup."""
        return bool(self._runs) and self._runs[-1].interrupted

    def interruption(self, owner: object) -> bool | None:
        """Whether the operation `run` awaits for `owner` is being interrupted to hold the session's wake-ups.

        `None` while it isn't being interrupted, or none runs for `owner`. Unlike `interrupting`, this is about that
        operation, not the newest, which may be another one started while it runs.
        """
        for entry in self._runs:
            if entry.owner is owner:
                return entry.hold if entry.interrupted else None
        return None

    @property
    def stopped_by_user(self) -> bool:
        """Whether the newest active operation is stopping because the user cancelled it, not because its caller was."""
        return self.interrupting and not self._runs[-1].external

    @property
    def interrupted_elapsed(self) -> float:
        """Seconds since the newest active operation was interrupted; `0` when none is interrupting."""
        if not self._runs or (interrupted_at := self._runs[-1].interrupted_at) is None:
            return 0
        return self._clock() - interrupted_at

    @property
    def stage(self) -> InterruptStage:
        """What cleanup step the newest active operation is waiting on; empty when none is reported."""
        return self._runs[-1].stage if self._runs else ''

    def set_stage(self, stage: InterruptStage) -> None:
        """Report the cleanup step the newest active operation is waiting on."""
        if not self._runs or self._runs[-1].stage == stage:
            return
        self._runs[-1].stage = stage
        if self.on_change is not None:
            self.on_change()

    @property
    def elapsed(self) -> float:
        """Seconds the operation `run` awaits now has been running; `0` when none is."""
        return self._clock() - self._runs[-1].started if self._runs else 0

    def cancel(self, *, exit_on_repeat: bool = True, hold: bool = True) -> bool:
        """Interrupt active work from an editor key without sending a process signal.

        Without `hold`, the operation reports `last_hold` as `False`, unless another cancel of it holds.
        """
        if not self._runs:
            return False
        self._runs[-1].cancel(exit_on_repeat, hold)
        return True

    def focus(self, *, signals: bool) -> None:
        """Take Ctrl+C, or give it up, also for the operation `run` awaits now: the terminal moved to or from it."""
        self.signals = signals
        if self._runs:
            handler = self._runs[-1].handler
            self._take(handler) if signals else self._give(handler)

    async def run(self, operation: Awaitable[None], *, visible: bool = True, owner: object = None) -> bool:
        """Return false for user cancellation; propagate external task cancellation.

        `owner`, when given, is what `interruption` asks about the operation by.
        """
        loop = asyncio.get_running_loop()

        async def invoke() -> None:
            await operation

        task = asyncio.create_task(invoke())

        def cancel(exit_on_repeat: bool, hold: bool) -> None:
            if exit_on_repeat:
                self.press()
            # Any cancel that holds wins: the user's Esc after a cancel that does not still holds.
            entry.hold = entry.hold or hold
            if not entry.interrupted:
                entry.interrupted = True
                entry.interrupted_at = self._clock()
                task.cancel()
                if self.on_change is not None:
                    self.on_change()

        def on_signal(signum: int, frame: FrameType | None) -> None:
            # A Python signal handler can run between any two bytecodes, including inside asyncio's
            # own callbacks, such as `asyncio.shield` checking and then setting its result.
            # Cancelling from the loop keeps those steps whole and also wakes an idle selector.
            loop.call_soon_threadsafe(cancel, True, True)

        handler = _Handler(handle=on_signal, loop=loop)
        entry = _Run(cancel=cancel, started=self._clock(), handler=handler, visible=visible, owner=owner)
        self._runs.append(entry)
        try:
            self._take(handler)
            try:
                # `asyncio.wait` never forwards our own cancellation to `task`, so a
                # `CancelledError` here is always external and must propagate.
                await asyncio.wait({task})
            except asyncio.CancelledError:
                entry.external = True
                cancel(False, True)
                await _wait_out_cleanup(task, terminal_gone=self.terminal_gone)
                raise
            if entry.interrupted and task.cancelled():
                self.last_hold = entry.hold
                return False
            await task  # Re-raise the operation's failure, or a cancellation that was not ours.
            return True
        finally:
            self._runs.remove(entry)
            self._give(handler)
            if entry.interrupted and self.on_change is not None:
                self.on_change()

    def _take(self, handler: '_Handler') -> None:
        global _stop_waking
        if (
            self.signals
            and threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGINT) is not handler.handle
        ):
            # Taken before and replaced since: leave that place in the chain before taking the top.
            self._give(handler)
            if not _TAKEN:
                _stop_waking = wake_on_signals(handler.loop)
            handler.previous = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, handler.handle)
            _TAKEN.append(handler)

    def _give(self, handler: '_Handler') -> None:
        global _stop_waking
        if handler not in _TAKEN:
            return
        _TAKEN.remove(handler)
        if signal.getsignal(signal.SIGINT) is handler.handle:
            signal.signal(signal.SIGINT, handler.previous)
        else:
            # Another took Ctrl+C over this one, which ends first: that one gives it back to what this one replaced.
            for other in _TAKEN:
                if other.previous is handler.handle:
                    other.previous = handler.previous
        if not _TAKEN:
            stop, _stop_waking = _stop_waking, _no_wakeup
            stop()


@dataclass(kw_only=True, eq=False)
class _Run:
    cancel: Callable[[bool, bool], None]
    started: float
    handler: '_Handler'
    visible: bool = True
    interrupted: bool = False
    interrupted_at: float | None = None
    external: bool = False
    hold: bool = False
    """Whether a cancel of it asked to hold the session's wake-ups."""
    stage: InterruptStage = ''
    owner: object = None
    """What `Interrupts.interruption` finds it by; `None` for an operation run without one."""


@dataclass(kw_only=True, eq=False)
class _Handler:
    handle: Callable[[int, FrameType | None], None]
    loop: asyncio.AbstractEventLoop
    """The loop of the operation `handle` cancels."""
    previous: '_SignalHandler' = signal.SIG_DFL
    """What Ctrl+C did before `handle` took it."""


def wake_on_signals(loop: asyncio.AbstractEventLoop) -> Callable[[], None]:
    """Make a signal wake `loop` until the returned function is called.

    Python runs a signal handler only between bytecodes, so Ctrl+C landing as the loop blocks in its
    selector, or on another thread, would wait for the loop's next event, such as a quiet command
    ending. A wakeup fd lets the signal itself wake the selector. One already set, such as the one
    asyncio sets for `add_signal_handler` or the Windows proactor's, wakes the loop instead, for as
    long as its owner keeps it.
    """
    reader, writer = socket.socketpair()
    reader.setblocking(False)
    writer.setblocking(False)
    if (previous := signal.set_wakeup_fd(writer.fileno(), warn_on_full_buffer=False)) != -1:
        signal.set_wakeup_fd(previous)
        reader.close()
        writer.close()
        return _no_wakeup

    def stop() -> None:
        if (current := signal.set_wakeup_fd(-1)) != writer.fileno():
            # Replaced since, as by `add_signal_handler`: that one is its setter's to clear.
            signal.set_wakeup_fd(current)
        loop.remove_reader(reader)
        reader.close()
        writer.close()

    try:
        loop.add_reader(reader, _drain, reader)
    except BaseException:
        stop()
        raise
    return stop


def _drain(reader: socket.socket) -> None:
    """Empty the wakeup socket; a spurious wakeup finds it empty."""
    with contextlib.suppress(BlockingIOError):
        reader.recv(4096)


_SignalHandler: TypeAlias = Callable[[int, FrameType | None], object] | int | signal.Handlers | None

_TAKEN: list[_Handler] = []
"""The handlers holding Ctrl+C, oldest first, for every `Interrupts`: the process has one SIGINT handler."""


def _no_wakeup() -> None:
    """Undo nothing: `wake_on_signals` set no wakeup fd of its own."""


_stop_waking: Callable[[], None] = _no_wakeup
"""Undoes the `wake_on_signals` of the loop of the handlers in `_TAKEN`, which all run on the main thread's loop."""
