"""Observation seam and result part for background shell jobs."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic_ai.messages import DataCapabilityPart

ShellLaunchTool = Literal['shell', 'start_command']
"""The `Shell` tool that launched a background job."""


@dataclass(kw_only=True)
class ShellJobResultPart(
    DataCapabilityPart[str],
    namespace='shell',
    name='job_result',
    tag='tool_result',
    attributes=('tool_name', 'tool_call_id', 'outcome'),
):
    """A finished background shell job's result, delivered once the command exits.

    Data on the user channel in a `<tool_result>` tag naming the launching call,
    with `ToolResultSource` so the model treats the output as tool data, not user text.
    """

    tool_name: str
    """The shell tool that launched the job (`'shell'` or `'start_command'`)."""

    tool_call_id: str | None = None
    """The call id of the tool call that launched the job, if any."""

    outcome: str | None = None
    """`'failed'` when the command exited non-zero, matching `ToolReturnPart.outcome`."""


@dataclass(frozen=True, kw_only=True)
class BackgroundShellJob:
    """One background shell job launched during an agent run, for a host to watch until it exits."""

    job_id: str
    """The job directory basename inside the workspace."""

    command: str
    """The command string that was launched."""

    pid: int
    """The job supervisor's PID."""

    tool_name: ShellLaunchTool
    """The tool that launched the job (`'shell'` or `'start_command'`)."""

    tool_call_id: str | None = None
    """The call id of the tool call that launched the job, if any."""

    conversation_id: str | None = None
    """The conversation id of the run that launched the job, if any."""

    output_path: str
    """Path to the job's stdout or combined output log inside the workspace."""

    status_path: str
    """Path to the job's `status.json` inside the workspace."""

    _status: Callable[[], Awaitable[tuple[bool, int | None]]] = field(repr=False, compare=False)
    _read_result: Callable[[], Awaitable[tuple[int | None, str]]] = field(repr=False, compare=False)

    async def status(self) -> tuple[bool, int | None]:
        """Return `(running, exit_code)` from `Job.status()`."""
        return await self._status()

    async def read_result(self) -> tuple[int | None, str]:
        """Return `(exit_code, formatted_output)`, masked and tail-truncated like `check_command`."""
        return await self._read_result()


class ShellJobObserver(Protocol):
    """Host observer notified when `Shell` launches or settles a background job."""

    def on_job_started(self, job: BackgroundShellJob) -> None:
        """Called when a background shell job outlives its launching tool call."""
        ...

    def on_job_stopped(self, job_id: str, *, conversation_id: str | None) -> None:
        """Called when a background shell job's result was already collected or stopped by a tool call."""
        ...


_CURRENT_OBSERVER: ContextVar[ShellJobObserver | None] = ContextVar(
    'pydantic_ai_harness.shell.job_observer', default=None
)


def current_shell_job_observer() -> ShellJobObserver | None:
    """The active context's background shell job observer, if any."""
    return _CURRENT_OBSERVER.get()


@contextmanager
def observe_shell_jobs(observer: ShellJobObserver | None) -> Generator[None]:
    """Bind `observer` for background shell jobs launched in this execution context."""
    token = _CURRENT_OBSERVER.set(observer)
    try:
        yield
    finally:
        _CURRENT_OBSERVER.reset(token)
