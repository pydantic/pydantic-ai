"""Progress and background-job lifecycle events emitted by `Shell`.

Events carry command text and command output, so a UI that renders them must
treat the content as untrusted. They add no telemetry spans; core already
traces the tool call.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Literal, Protocol

from pydantic import AliasChoices, Field, GetPydanticSchema
from pydantic_core import core_schema
from typing_extensions import deprecated

from pydantic_ai import CapabilityEvent
from pydantic_ai_harness._warn import HarnessDeprecationWarning

SHELL_EVENTS = 'shell'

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
    def launch_tool(self) -> ShellLaunchTool:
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
        """Return `(running, exit_code)` from the job's `status.json`."""
        ...

    async def is_alive(self) -> bool:
        """Whether the job's supervisor process is still alive in the workspace."""
        ...


@dataclass(frozen=True, kw_only=True)
class _ShellJobHandle:
    """Internal concrete `BackgroundShellJob` created by `Shell`."""

    job_id: str
    command: str
    pid: int
    launch_tool: ShellLaunchTool
    tool_call_id: str | None = None
    conversation_id: str | None = None
    output_path: str
    status_path: str
    _status: Callable[[], Awaitable[tuple[bool, int | None]]] = field(repr=False, compare=False)
    _is_alive: Callable[[], Awaitable[bool]] = field(repr=False, compare=False)

    async def status(self) -> tuple[bool, int | None]:
        return await self._status()

    async def is_alive(self) -> bool:
        return await self._is_alive()


def make_background_shell_job(
    *,
    job_id: str,
    command: str,
    pid: int,
    launch_tool: ShellLaunchTool,
    tool_call_id: str | None = None,
    conversation_id: str | None = None,
    output_path: str,
    status_path: str,
    status: Callable[[], Awaitable[tuple[bool, int | None]]],
    is_alive: Callable[[], Awaitable[bool]],
) -> BackgroundShellJob:
    """Construct a `BackgroundShellJob` backed by `status` and `is_alive` callables."""
    return _ShellJobHandle(
        job_id=job_id,
        command=command,
        pid=pid,
        launch_tool=launch_tool,
        tool_call_id=tool_call_id,
        conversation_id=conversation_id,
        output_path=output_path,
        status_path=status_path,
        _status=status,
        _is_alive=is_alive,
    )


_JOB_HANDLE_SCHEMA = GetPydanticSchema(
    lambda _source, _handler: core_schema.any_schema(
        serialization=core_schema.plain_serializer_function_ser_schema(lambda _: None)
    )
)


@dataclass(kw_only=True)
class CommandStartedEvent(CapabilityEvent, namespace=SHELL_EVENTS):
    """A command supervisor has started; its output log combines stdout and stderr."""

    command: str
    pid: int


@dataclass(kw_only=True)
class CommandOutputEvent(CapabilityEvent, namespace=SHELL_EVENTS):
    """A bounded chunk of the command's combined output log."""

    text: str


@dataclass(kw_only=True)
class CommandFinishedEvent(CapabilityEvent, namespace=SHELL_EVENTS):
    """The tool stopped waiting for the command, which may still be running.

    `exit_code` is `None` while no completed status has been published.
    """

    pid: int
    output_path: str
    status_path: str
    exit_code: int | None
    truncated: bool
    """Whether output beyond the per-call event budget was left in the log, or `max_log_bytes` emptied it."""
    line_count: Annotated[int | None, Field(validation_alias=AliasChoices('line_count', 'total_lines'))] = 0
    """Logical lines in the log up to 1 MiB; `None` for larger logs, which are not scanned, and emptied ones."""

    @property
    @deprecated('`total_lines` is deprecated, use `line_count` instead.', category=HarnessDeprecationWarning)
    def total_lines(self) -> int | None:
        """Deprecated alias for `line_count`."""
        return self.line_count


@dataclass(kw_only=True)
class CommandBackgroundedEvent(CapabilityEvent, namespace=SHELL_EVENTS):
    """A command outlived its launching tool call (`shell` or `start_command`) and continues in the background."""

    job_id: str
    command: str
    pid: int
    launch_tool: ShellLaunchTool
    output_path: str
    status_path: str
    job: Annotated[BackgroundShellJob | None, Field(exclude=True), _JOB_HANDLE_SCHEMA] = field(
        default=None, repr=False, compare=False
    )
    """Live handle for polling the background job in-process; excluded from serialization."""


@dataclass(kw_only=True)
class CommandCollectedEvent(CapabilityEvent, namespace=SHELL_EVENTS):
    """A background command was collected once finished (`check_command`) or stopped (`stop_command`)."""

    job_id: str
