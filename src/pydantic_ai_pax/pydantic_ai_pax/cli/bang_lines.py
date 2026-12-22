"""`!` lines run beside the live composer: shown in its panel, stopped with Esc, moved to the background with Ctrl+B."""

import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import anyio
from anyio import create_task_group
from anyio.abc import TaskGroup
from rich.text import Text

from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.tool_output import one_line, terminal_text


@dataclass(eq=False)
class BangLine:
    """One running `!` line, as its panel row shows it."""

    command: str
    started: float
    id: str = ''
    """Short and per session, as `/tasks stop ID` takes it."""
    activity: str = 'resolving workspace'
    """What the row shows after the elapsed time: the workspace being resolved, then the latest output line."""
    echo: bool = True
    """Whether it runs in the foreground, streaming to the transcript: not once backgrounded, nor one typed during a turn."""
    backgrounded: bool = False
    moved: anyio.Event = field(default_factory=anyio.Event)
    done: anyio.Event = field(default_factory=anyio.Event)
    _interrupts: Interrupts = field(default_factory=lambda: Interrupts(signals=False))

    def output(self, text: str) -> None:
        """Show the last non-blank line of `text` in the row."""
        if line := next((line for line in reversed(Text.from_ansi(text).plain.splitlines()) if line.strip()), ''):
            self.activity = one_line(line)

    async def run(self, operation: Awaitable[None]) -> bool:
        """Await `operation`, returning false if `cancel` stopped it; cancelled once, so its cleanup can await."""
        return await self._interrupts.run(operation)

    def cancel(self) -> None:
        """Stop the innermost `run`: the command once it started, else the workspace resolution."""
        self._interrupts.cancel(exit_on_repeat=False)

    async def settled(self) -> None:
        """Wait until the line ends or moves to the background."""
        async with create_task_group() as race:

            async def moved() -> None:
                await self.moved.wait()
                race.cancel_scope.cancel()

            race.start_soon(moved)
            await self.done.wait()
            race.cancel_scope.cancel()


class BangLines:
    """The `!` lines a session runs, and the task group that keeps backgrounded ones running until it ends."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.lines: list[BangLine] = []
        self._started = 0
        self._group: TaskGroup | None = None

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[None]:
        """Run lines until the session ends, stopping those still running then; the body's own error propagates unchanged."""
        try:
            async with create_task_group() as group:
                self._group = group
                try:
                    yield
                finally:
                    self._group = None
                    group.cancel_scope.cancel()
        except BaseExceptionGroup as errors:
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0] from None
            raise  # pragma: no cover -- a line failing beside a failing session

    @property
    def open(self) -> bool:
        return self._group is not None

    def start(self, command: str, execute: Callable[[BangLine], Awaitable[None]], *, echo: bool = True) -> BangLine:
        """Start `execute` for `command`'s line in the session's group, listed in the panel until it ends."""
        assert self._group is not None
        self._started += 1
        line = BangLine(command, self.clock(), id=f'sh{self._started}', echo=echo)
        self.lines.append(line)

        async def body() -> None:
            try:
                await line.run(execute(line))
            finally:
                self.lines.remove(line)
                line.done.set()

        self._group.start_soon(body)
        return line

    def busy(self) -> bool:
        return bool(self.lines)

    def find(self, line_id: str) -> BangLine | None:
        """The running line with ID `line_id`."""
        return next((line for line in self.lines if line.id == line_id), None)

    def promote(self) -> str:
        """Move the newest foreground line to the background; `''` when none runs in the foreground."""
        line = next((line for line in reversed(self.lines) if line.echo), None)
        if line is None:
            return ''
        line.backgrounded, line.echo = True, False
        line.moved.set()
        return f'Moved `! {one_line(line.command)}` to background.'

    def rows(self, glyph: str) -> tuple[str, ...]:
        accent, info, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.INFO), theme.sgr(theme.MUTED)
        now = self.clock()
        rows: list[str] = []
        for line in self.lines:
            details = [format_duration(max(0.0, now - line.started)), terminal_text(line.activity, keep='')]
            details.append(f'{accent}Ctrl+B{muted} background' if line.echo else f'/tasks stop {line.id}')
            command = one_line(line.command)
            rows.append(
                f'{accent}{glyph} {info}! {command} {muted}[{line.id}] · {" · ".join(filter(None, details))}\x1b[0m'
            )
        return tuple(rows)
