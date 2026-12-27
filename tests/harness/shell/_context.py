"""Shared doubles and helpers for background shell job tests."""

from __future__ import annotations

import contextlib
import os
import signal
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from inspect import isawaitable
from pathlib import Path

import anyio

from pydantic_ai import ModelMessage, ModelRequest, RunContext, TextPart, ToolCallPart
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionDef, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.shell import BackgroundShellJob, ShellJobFinishedPart, ShellLaunchTool
from tests._timeouts import READINESS_WAIT_TIMEOUT


def streamed(respond: FunctionDef) -> FunctionModel:
    """A `FunctionModel` that streams `respond`'s reply as one delta per part, like a speculative run."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        result = respond(messages, info)
        response = await result if isawaitable(result) else result
        for index, part in enumerate(response.parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id
                    )
                }

    return FunctionModel(respond, stream_function=stream)


def run_context(working_dir: Path) -> RunContext[None]:
    return RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        workspace=Workspace(LocalWorkspaceBackend(working_dir)),
    )


@dataclass(frozen=True, kw_only=True)
class FakeJob:
    """A `BackgroundShellJob` double driven by `status_fn` and an optional `alive_fn`."""

    status_fn: Callable[[], Awaitable[tuple[bool, int | None]]]
    job_id: str = 'a' * 32
    command: str = 'echo hi'
    pid: int = 1234
    launch_tool: ShellLaunchTool = 'shell'
    tool_call_id: str | None = 'call_1'
    conversation_id: str | None = 'conv-1'
    output_path: str = '/tmp/output.log'
    status_path: str = '/tmp/status.json'
    alive_fn: Callable[[], Awaitable[bool]] | None = None

    async def status(self) -> tuple[bool, int | None]:
        return await self.status_fn()

    async def is_alive(self) -> bool:
        return True if self.alive_fn is None else await self.alive_fn()


@dataclass(frozen=True, kw_only=True)
class StoppableFakeJob(FakeJob):
    """A `StoppableShellJob` double driven by `kill_fn`."""

    kill_fn: Callable[[], Awaitable[None]]

    async def kill(self) -> None:
        await self.kill_fn()


def fake_job(
    *,
    status: Callable[[], Awaitable[tuple[bool, int | None]]],
    job_id: str = 'a' * 32,
    pid: int = 1234,
    conversation_id: str | None = 'conv-1',
    launch_tool: ShellLaunchTool = 'shell',
    tool_call_id: str | None = 'call_1',
    output_path: str = '/tmp/output.log',
    status_path: str = '/tmp/status.json',
    is_alive: Callable[[], Awaitable[bool]] | None = None,
    kill: Callable[[], Awaitable[None]] = anyio.lowlevel.checkpoint,
) -> BackgroundShellJob:
    return StoppableFakeJob(
        job_id=job_id,
        pid=pid,
        launch_tool=launch_tool,
        tool_call_id=tool_call_id,
        conversation_id=conversation_id,
        output_path=output_path,
        status_path=status_path,
        status_fn=status,
        alive_fn=is_alive,
        kill_fn=kill,
    )


def release_fifo(path: Path) -> None:
    """Release a FIFO reader parked in `cat` by opening the write end (non-blocking)."""
    with contextlib.suppress(OSError):
        os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))


async def open_gate(path: Path) -> None:
    """Open the FIFO write end in a thread so a parked `cat` reader sees EOF."""

    def _write() -> None:
        with path.open('wb'):
            pass

    await anyio.to_thread.run_sync(_write)


def job_notices(messages: Sequence[ModelMessage]) -> list[ShellJobFinishedPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ShellJobFinishedPart)
    ]


def parse_command_id(result: str) -> str:
    assert 'ID: ' in result, f'Expected "ID: " in result: {result!r}'
    return result.split('ID: ')[1].strip()


def tool_return_text(messages: list[ModelMessage], tool_name: str) -> str:
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            for part in reversed(message.parts):
                if isinstance(part, ToolReturnPart) and part.tool_name == tool_name and isinstance(part.content, str):
                    return parse_command_id(part.content) if tool_name == 'start_command' else part.content
    raise AssertionError(f'no {tool_name} return in messages')  # pragma: no cover


def set_deadline(seconds: int) -> str:
    return f'end=$(($(date +%s)+{seconds}))'


SET_DEADLINE = set_deadline(READINESS_WAIT_TIMEOUT)
"""Shell that sets `$end`, the time a held job gives up: a test waits that long for what it causes, so only a hang reaches it."""

PAST_DEADLINE = '[ $(date +%s) -ge $end ]'


def bounded_until(condition: str, *, sleep: str = '0.01', seconds: int = READINESS_WAIT_TIMEOUT) -> str:
    """Shell that waits until `condition` holds, or the deadline, `seconds` from the start, has passed.

    A job runs under `setsid`, so one that outlives a killed pytest waits on a file in a removed test directory
    unless its wait ends on its own.
    """
    return f'{set_deadline(seconds)}; until {condition} || {PAST_DEADLINE}; do sleep {sleep}; done'


def kill_jobs(working_dir: Path) -> None:
    """Signal the process group of every job a test started under `working_dir`.

    A handle holds `<pid> <process group or ->`, as the launcher records it.
    """
    for handle in working_dir.glob('.pydantic-ai-harness/shell/*/handle'):
        with contextlib.suppress(OSError):
            fields = handle.read_text().split()
            if len(fields) > 1 and fields[1].isdigit():
                os.killpg(int(fields[1]), signal.SIGKILL)
