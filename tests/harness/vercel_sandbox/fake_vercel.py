"""Controllable fake for the Vercel Sandbox SDK boundary: `SandboxClient` and the `Sandbox` handles it returns.

The exception classes and `SandboxStatus` are the real ones from the installed SDK, so the backend's
`isinstance`, status-code and status checks run against what production raises and reports.

Commands run on the host under `host_root`, in a session of their own, as `Sandbox.run_command` runs them:
each output chunk is written as `bytes` to the binary `stdout` and `stderr` objects as it arrives (a text
stream is refused, as the SDK refuses it), `on_start` gets a handle
whose `kill()` sends the process group SIGKILL, and the call returns once the command exits, even while a
background child holds its output open. Cancelling the call does not stop the command. Destroying or
stopping a sandbox kills its commands, and a command running then fails with `SandboxStreamError`.

Each lookup returns a `FakeHandle` bound to the client that made it, and a handle whose client is closed
fails, as the SDK's handles do.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import anyio
import httpx2
from typing_extensions import TypedDict
from vercel.sandbox import SandboxApiError, SandboxResources, SandboxStatus, SandboxStreamError

from tests._timeouts import READINESS_WAIT_TIMEOUT

# Output a command writes after it exits is read for this long, then dropped.
_DRAIN_GRACE = 0.05
_EXIT_POLL = 0.01

# Vercel's image is Amazon Linux 2023, whose `/bin/sh` is bash; resolved once, since a command's `env` can replace `PATH`.
_BASH = shutil.which('bash') or '/bin/bash'


def api_error(status_code: int, code: str = 'error') -> SandboxApiError:
    """A `SandboxApiError` as the SDK builds it from an API response."""
    response = httpx2.Response(status_code, request=httpx2.Request('GET', 'https://vercel.com/api/v2/sandboxes'))
    return SandboxApiError(response, f'Sandbox API error {status_code}', data={'error': {'code': code}})


def _raise_sink_error(readers: list[asyncio.Task[None]]) -> None:
    """Raise an output sink's error at once: the SDK writes each chunk inline, so its error ends the call."""
    for task in readers:
        if task.done():
            task.result()


class CreateOptions(TypedDict):
    """The options the backend passes `get_or_create_sandbox`, besides the name."""

    image: str | None
    resources: SandboxResources | None
    persistent: bool
    execution_time_limit: int


@dataclass
class FakeCommand:
    """What `on_start` gets: the started command, killable by its process group."""

    process: asyncio.subprocess.Process

    async def kill(self) -> None:
        with suppress(ProcessLookupError, PermissionError):  # macOS reports EPERM for an exited group
            os.killpg(self.process.pid, signal.SIGKILL)


@dataclass
class FakeCompleted:
    returncode: int
    stdout: bytes | None = None
    stderr: bytes | None = None


@dataclass
class FakeSandbox:
    owner: FakeVercel
    name: str
    persistent: bool = True
    status: SandboxStatus = SandboxStatus.RUNNING
    create_options: CreateOptions | None = None
    # Lookups that report the sandbox `pending` before it runs.
    pending_polls: int = 0
    processes: list[asyncio.subprocess.Process] = field(default_factory=list[asyncio.subprocess.Process])

    async def run_command(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: dict[str, str] | None = None,
        stdout: BinaryIO | None = None,
        stderr: BinaryIO | None = None,
        capture_output: bool = False,
        on_start: Callable[[FakeCommand], object] | None = None,
        kill_after: float | None = None,
    ) -> FakeCompleted:
        owner = self.owner
        owner.check_call()
        owner.kill_afters.append(kill_after)
        if owner.run_error is not None:
            raise owner.run_error
        process = await asyncio.create_subprocess_exec(
            _BASH if command == '/bin/sh' else command,
            *args,
            cwd=owner.host_root,
            env={'PATH': os.environ['PATH'], **(env or {})},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self.processes.append(process)
        owner.processes.append(process)
        if on_start is not None:
            on_start(FakeCommand(process))
        assert process.stdout is not None and process.stderr is not None
        captured: dict[str, list[bytes]] = {'stdout': [], 'stderr': []}

        async def read(pipe: asyncio.StreamReader, name: str, sink: BinaryIO | None) -> None:
            while data := await pipe.read(65536):
                captured[name].append(data)
                if sink is not None:
                    sink.write(data)
                    sink.flush()

        readers = [
            asyncio.create_task(read(process.stdout, 'stdout', stdout)),
            asyncio.create_task(read(process.stderr, 'stderr', stderr)),
        ]
        owner.readers.extend(readers)
        try:
            # `Process.wait()` would also wait for a background child to close the pipes.
            # real-wait: polls a real subprocess's exit, which no event signals before its pipes close
            while process.returncode is None:
                _raise_sink_error(readers)
                await asyncio.sleep(_EXIT_POLL)
            # real-wait: a background child can hold the pipes open forever; Vercel stops reading at exit too
            await asyncio.wait(readers, timeout=_DRAIN_GRACE)
            _raise_sink_error(readers)
        finally:
            for task in readers:
                task.cancel()
        if self.status is not SandboxStatus.RUNNING:
            raise SandboxStreamError('The sandbox session stopped', code='sandbox_stopped')
        assert process.returncode is not None
        if not capture_output:
            return FakeCompleted(process.returncode)
        return FakeCompleted(process.returncode, b''.join(captured['stdout']), b''.join(captured['stderr']))

    async def destroy(self, *, delete_orphan_snapshots: bool = False) -> None:
        self.owner.check_call()
        self.end(SandboxStatus.STOPPED)
        del self.owner.sandboxes[self.name]
        self.owner.destroyed.append(self.name)
        self.owner.orphan_snapshot_deletes.append(delete_orphan_snapshots)

    def end(self, status: SandboxStatus) -> None:
        """End the session as Vercel does when it stops or destroys the sandbox: its commands are killed."""
        self.status = status
        for process in self.processes:
            # The whole group, even once its leader exited: a command's background children outlive it.
            with suppress(ProcessLookupError, PermissionError):  # macOS reports EPERM for an exited group
                os.killpg(process.pid, signal.SIGKILL)


@dataclass
class FakeHandle:
    """A `Sandbox` handle: the sandbox's state, reached through the client that fetched it."""

    sandbox: FakeSandbox
    client: FakeClient

    def _live(self) -> FakeSandbox:
        # Only a backend that keeps a stale handle gets here.
        if self.client.closed:  # pragma: no cover
            raise RuntimeError('SDK session is closed')
        return self.sandbox

    @property
    def name(self) -> str:
        return self._live().name

    @property
    def status(self) -> SandboxStatus:
        return self._live().status

    @property
    def persistent(self) -> bool:
        return self._live().persistent

    @property
    def run_command(self):
        return self._live().run_command

    @property
    def destroy(self):
        return self._live().destroy


class FakeClient:
    def __init__(self, owner: FakeVercel) -> None:
        self._owner = owner
        self.closed = False
        self.closes = 0

    async def get_or_create_sandbox(
        self,
        *,
        name: str,
        image: str | None,
        resources: SandboxResources | None,
        persistent: bool,
        execution_time_limit: int,
    ) -> tuple[FakeHandle, bool]:
        owner = self._owner
        owner.create_names.append(name)
        owner.create_called.set()
        if owner.create_gate is not None:
            await owner.create_gate.wait()
        owner.check_call()
        if owner.create_errors:
            raise owner.create_errors.pop(0)
        if name in owner.sandboxes:
            return FakeHandle(owner.sandboxes[name], self), False
        sandbox = owner.add(name, persistent=persistent)
        sandbox.create_options = CreateOptions(
            image=image, resources=resources, persistent=persistent, execution_time_limit=execution_time_limit
        )
        if owner.lost_replies:
            owner.lost_replies -= 1
            raise httpx2.ReadError('the connection closed before the reply arrived')
        return FakeHandle(sandbox, self), True

    async def get_sandbox(self, *, name: str) -> FakeHandle:
        owner = self._owner
        owner.check_call()
        if owner.get_errors:
            raise owner.get_errors.pop(0)
        if (sandbox := owner.sandboxes.get(name)) is None:
            raise api_error(404, 'not_found')
        if sandbox.pending_polls:
            sandbox.pending_polls -= 1
            sandbox.status = SandboxStatus.PENDING if sandbox.pending_polls else SandboxStatus.RUNNING
        return FakeHandle(sandbox, self)

    async def aclose(self) -> None:
        self.closed = True
        self.closes += 1
        if self._owner.close_gate is not None:
            await self._owner.close_gate.wait()
        if self._owner.close_error is not None:
            raise self._owner.close_error


class FakeVercel:
    """The fake's control surface: its sandboxes, the clients opened, and errors to inject."""

    def __init__(self) -> None:
        self.host_root = Path('/')
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.clients: list[FakeClient] = []
        self.create_names: list[str] = []
        # Set once a create has been called.
        self.create_called = asyncio.Event()
        self.destroyed: list[str] = []
        # Per destroy, whether it also deleted the snapshots no other sandbox uses.
        self.orphan_snapshot_deletes: list[bool] = []
        # While set, a create waits for it before answering.
        self.create_gate: asyncio.Event | None = None
        # Creates that make the sandbox, then lose the reply.
        self.lost_replies = 0
        # While set, closing a client waits for it.
        self.close_gate: asyncio.Event | None = None
        # Raised by the next creates, in order.
        self.create_errors: list[Exception] = []
        # Raised by every call while set.
        self.call_error: Exception | None = None
        # Raised by the next `get_sandbox` lookups, in order.
        self.get_errors: list[Exception] = []
        # The `kill_after` each `run_command` was given.
        self.kill_afters: list[float | None] = []
        # Raised by every `run_command` while set.
        self.run_error: Exception | None = None
        self.close_error: Exception | None = None
        # Every command started and its pipe readers, which `reap` finishes before it reads the pipes itself.
        self.processes: list[asyncio.subprocess.Process] = []
        self.readers: list[asyncio.Task[None]] = []

    def create(self) -> FakeClient:
        """Stands in for `SandboxClient.create()`."""
        client = FakeClient(self)
        self.clients.append(client)
        return client

    def add(
        self, name: str = 'existing', *, persistent: bool = True, status: SandboxStatus = SandboxStatus.RUNNING
    ) -> FakeSandbox:
        sandbox = self.sandboxes[name] = FakeSandbox(self, name, persistent=persistent, status=status)
        return sandbox

    @property
    def only(self) -> FakeSandbox:
        (sandbox,) = self.sandboxes.values()
        return sandbox

    def check_call(self) -> None:
        if self.call_error is not None:
            raise self.call_error

    async def reap(self) -> None:
        """Kill what the test left running and close its pipes, so nothing outlives the test's event loop.

        A command cancelled mid-run, as a timeout does, leaves its process and pipes behind. asyncio keeps
        a pipe open until it is read to the end, so each one is read here.
        """
        if not self.processes:
            return  # Nothing to close, and a test under Trio has no asyncio loop to close it on.
        for task in self.readers:
            task.cancel()
        await asyncio.gather(*self.readers, return_exceptions=True)
        for process in self.processes:
            assert process.stdout is not None and process.stderr is not None
            with suppress(ProcessLookupError, PermissionError):  # macOS reports EPERM for an exited group
                os.killpg(process.pid, signal.SIGKILL)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await process.stdout.read()
                await process.stderr.read()
                await process.wait()
        # real-wait: asyncio closes a finished process's transport in callbacks on the loop's next turns
        await asyncio.sleep(_EXIT_POLL)
