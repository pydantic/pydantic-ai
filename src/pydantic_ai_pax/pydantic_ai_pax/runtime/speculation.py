"""The code mode and Speculative Execution switches, the session counters, and the pinned row they paint.

`run.code_mode`, on by default, folds tools into a `run_code` tool (the eager Monty sandbox by default,
or a local IPython kernel when `run.code_mode_backend = 'ipython'`). The speculation switch
is the `run.speculative_code_mode` setting, off by default; it also launches read-only calls early,
and turns on code mode for its runs. `Ctrl+X Ctrl+S` flips it and saves it at once. Core binds a run's tools when it starts, so a turn already running keeps
the tools it started with and the next prompt uses the new value; meanwhile the pinned row keeps
counting for the running turn and says the change is pending. The wiring itself lives in
`speculative_mode`, imported only when a run binds it so Monty stays out of startup.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rich.console import Console

from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.cli.install import install_hint
from pydantic_ai_pax.runtime.repl_state import ReplStates
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text

if TYPE_CHECKING:
    from pydantic_ai_pax.runtime.ipython_mode import SessionIPythonKernel

SETTING = 'run.speculative_code_mode'
TOGGLE_KEYS = 'Ctrl+X Ctrl+S'


@dataclass(kw_only=True)
class SpeculationCounters:
    """Session totals behind the pinned row; toggling off hides the row but keeps them.

    - `hits`: sandbox calls that adopted a speculative launch.
    - `misses`: speculation-eligible calls that ran without a matching launch.
    - `wasted`: launches the harness discarded without a claim.
    - `speculative_ms`: summed durations of fully hidden claimed calls. Partial hits count as
      hits, but their timing is excluded because the harness does not report the wait.
    - `eager_ms`: summed sandbox call time that overlapped `run_code` argument streaming.

    Both timings are lower bounds on hidden call latency, not wall-clock speedup, since
    concurrent calls can overlap.
    """

    hits: int = 0
    misses: int = 0
    wasted: int = 0
    speculative_ms: float = 0.0
    eager_ms: float = 0.0

    def row(self) -> str:
        """One styled row; counts light up only when non-zero, the saved total is the headline.

        Only brand roles are used, so `/theme` recolours the row with the rest of the shell.
        """
        muted, reset = theme.sgr(theme.MUTED), '\x1b[0m'
        counts = f'{muted} \u00b7 {reset}'.join(
            _lit(bool(value), f'{value} {singular if value == 1 else plural}', role)
            for value, singular, plural, role in (
                (self.hits, 'hit', 'hits', theme.SUCCESS),
                (self.misses, 'miss', 'misses', theme.WARNING),
                (self.wasted, 'wasted', 'wasted', theme.ERROR),
            )
        )
        total = _seconds(self.speculative_ms + self.eager_ms)
        saved = _lit(total != '0.0', f'saved \u2265 {total}s', theme.SUCCESS)
        return f'{theme.sgr(theme.ACCENT)}Speculative Execution{reset}  {counts}    {saved}'


@dataclass(kw_only=True)
class Speculation:
    """The shell's handle on the switch: toggle it, paint its row, and bind it to a run."""

    context: CommandContext
    console: Console
    counters: SpeculationCounters = field(default_factory=SpeculationCounters)
    repl_states: ReplStates | None = None
    """Where each session's `run_code` REPL is kept between prompts; `None` keeps it to one run."""
    session_id: Callable[[], str | None] = lambda: None
    """The live session's active conversation ID, used to scope a shared IPython kernel to its turns."""
    _ipython_kernel: 'SessionIPythonKernel | None' = field(default=None, init=False, repr=False)
    """The session's shared `SessionIPythonKernel`, created lazily when `run.code_mode_backend == 'ipython'`."""
    _running: bool | None = field(default=None, init=False, repr=False)
    """The switch as the running turn bound it, or `None` between turns."""

    @property
    def enabled(self) -> bool:
        """Read the effective setting each time, so `/set` and the chord agree."""
        return self.context.setting(SETTING) is True

    @property
    def code_mode(self) -> bool:
        """The effective `run.code_mode`: off while a plugin such as `freehand` holds off the context."""
        return self.context.setting('run.code_mode') is True

    @property
    def _pending(self) -> bool:
        """Whether the switch differs from what the running turn bound."""
        return self._running is not None and self._running != self.enabled

    @contextmanager
    def turn(self) -> Generator[None]:
        """Remember the switch as the turn starting now binds it, until the turn ends."""
        self._running = self.enabled
        try:
            yield
        finally:
            self._running = None

    def toggle(self) -> str:
        """Flip and persist the switch; return the footer notice."""
        enabled = not self.enabled
        try:
            self.context.set_setting([SETTING, 'true' if enabled else 'false'])
        except ValueError as exc:
            return str(exc)
        state = 'on' if enabled else 'off'
        if self.context.settings.code_mode_backend == 'ipython':
            return (
                f'Speculative execution {state}, but it only applies to the Monty backend (current backend: ipython).'
            )
        if self._pending:
            return f'Speculative execution {state} from the next prompt; this turn keeps its tools.'
        return f'Speculative execution {state}. {TOGGLE_KEYS} toggles it.'

    def row(self) -> str:
        """The pinned stats row while the switch or the running turn has speculation on.

        When the two differ, the row says what the next prompt gets.
        """
        if not (self.enabled or self._running) or self.context.settings.code_mode_backend == 'ipython':
            return ''
        if not self._pending:
            return self.counters.row()
        state = 'on' if self.enabled else 'off'
        return f'{self.counters.row()}    {theme.sgr(theme.MUTED)}{state} from the next prompt\x1b[0m'

    async def close(self) -> None:
        """Shut down the session's IPython kernel, if one was created."""
        kernel, self._ipython_kernel = self._ipython_kernel, None
        if kernel is not None:
            await kernel.close()

    async def close_unused(self) -> None:
        """Shut down the IPython kernel once code mode is off or runs on another backend."""
        if not (self.code_mode and self.context.settings.code_mode_backend == 'ipython'):
            await self.close()

    def capabilities(
        self, granted: Sequence[AgentCapability[AgentDepsT]] | None
    ) -> 'list[AbstractCapability[AgentDepsT]]':
        """The code-mode bundle for one run (Monty or optional IPython), or nothing with code mode off.

        `granted` is the run's other capabilities; the Monty sandbox mounts only what their `FileSystem` allows,
        and nothing when they are unknown (`None`).
        """
        if self.context.settings.code_mode_backend == 'ipython':
            if not self.code_mode:
                return []
            try:
                from pydantic_ai_pax.runtime.ipython_mode import SessionIPythonKernel, ipython_capabilities
            except ImportError as exc:
                message = f'IPython code mode is unavailable: {exc}. Install Pax with it: {install_hint("ipython")}.'
                self.console.print(
                    terminal_plain_text(message),
                    style=theme.color(theme.WARNING),
                    markup=False,
                )
                return []
            if self._ipython_kernel is None:
                self._ipython_kernel = SessionIPythonKernel(session_id=self.session_id)
            return ipython_capabilities(
                granted,
                session_kernel=self._ipython_kernel,
                permission_mode=lambda: self.context.settings.permissions,
            )
        if not (self.enabled or self.code_mode):
            return []
        try:
            from pydantic_ai_pax.runtime.speculative_mode import speculative_capabilities
        except ImportError as exc:
            message = terminal_plain_text(f'Code mode is unavailable: {exc}')
            self.console.print(message, style=theme.color(theme.WARNING), markup=False)
            return []
        return speculative_capabilities(self.counters, granted, speculate=self.enabled, repl_states=self.repl_states)


def _lit(on: bool, text: str, role: str) -> str:
    return f'{theme.sgr(role, bold=True) if on else theme.sgr(theme.MUTED)}{text}\x1b[0m'


def _seconds(ms: float) -> str:
    """Round down so the displayed total stays a lower bound."""
    return f'{ms // 100 / 10:.1f}'
