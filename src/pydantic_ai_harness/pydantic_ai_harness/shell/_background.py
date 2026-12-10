"""Observation seam for background shell jobs."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal, Protocol

ShellLaunchTool = Literal['shell', 'start_command']
"""The `Shell` tool that launched a background job."""


class BackgroundShellJob(Protocol):
    """One background shell job launched during an agent run, for a host to watch until it exits."""

    @property
    def job_id(self) -> str:
        """The job directory basename inside the workspace."""
        ...

    @property
    def command(self) -> str:
        """The command string that was launched."""
        ...

    @property
    def pid(self) -> int:
        """The job supervisor's PID."""
        ...

    @property
    def tool_name(self) -> ShellLaunchTool:
        """The tool that launched the job (`'shell'` or `'start_command'`)."""
        ...

    @property
    def tool_call_id(self) -> str | None:
        """The call id of the tool call that launched the job, if any."""
        ...

    @property
    def conversation_id(self) -> str | None:
        """The conversation id of the run that launched the job, if any."""
        ...

    @property
    def output_path(self) -> str:
        """Path to the job's stdout or combined output log inside the workspace."""
        ...

    @property
    def status_path(self) -> str:
        """Path to the job's `status.json` inside the workspace."""
        ...

    async def status(self) -> tuple[bool, int | None]:
        """Return `(running, exit_code)` from `Job.status()`."""
        ...

    async def read_result(self) -> tuple[int | None, str]:
        """Return `(exit_code, formatted_output)`, masked and tail-truncated like `check_command`."""
        ...


@dataclass(frozen=True, kw_only=True)
class _ShellJobHandle:
    """Internal concrete `BackgroundShellJob` created by `ShellToolset`."""

    job_id: str
    command: str
    pid: int
    tool_name: ShellLaunchTool
    tool_call_id: str | None = None
    conversation_id: str | None = None
    output_path: str
    status_path: str
    _status: Callable[[], Awaitable[tuple[bool, int | None]]] = field(repr=False, compare=False)
    _read_result: Callable[[], Awaitable[tuple[int | None, str]]] = field(repr=False, compare=False)

    async def status(self) -> tuple[bool, int | None]:
        return await self._status()

    async def read_result(self) -> tuple[int | None, str]:
        return await self._read_result()


def make_background_shell_job(
    *,
    job_id: str,
    command: str,
    pid: int,
    tool_name: ShellLaunchTool,
    tool_call_id: str | None = None,
    conversation_id: str | None = None,
    output_path: str,
    status_path: str,
    status: Callable[[], Awaitable[tuple[bool, int | None]]],
    read_result: Callable[[], Awaitable[tuple[int | None, str]]],
) -> BackgroundShellJob:
    """Construct a `BackgroundShellJob` backed by `status` and `read_result` callables."""
    return _ShellJobHandle(
        job_id=job_id,
        command=command,
        pid=pid,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        conversation_id=conversation_id,
        output_path=output_path,
        status_path=status_path,
        _status=status,
        _read_result=read_result,
    )


class ShellJobObserver(Protocol):
    """Host observer notified when `Shell` launches or collects a background job."""

    def on_job_started(self, job: BackgroundShellJob) -> None:
        """Called when a background shell job outlives its launching tool call."""
        ...

    def on_job_collected(self, job_id: str, *, conversation_id: str | None) -> None:
        """Called when a finished job is collected by `check_command` or stopped by `stop_command`."""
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
