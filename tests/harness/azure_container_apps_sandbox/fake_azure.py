"""A simple host-backed fake of the Azure Container Apps Sandbox SDK for `AzureContainerAppsSandbox` tests.

Tests never reach Azure: `FakeAzure` stands in for the sandbox group, and its clients subclass the SDK's own
`SandboxGroupClient` and `SandboxClient`, answering with the SDK's own models (`ExecResult`, `Sandbox`) and raising
`azure-core`'s own exceptions.

A command runs on the host under `/bin/sh -c` in `root`, as one blocking call like the service's `exec`. On hosts
without `setsid` (such as macOS), a tiny Python `setsid` shim is prepended to `PATH` so session isolation and
process-group stops work identically to Linux.
"""

from __future__ import annotations

import asyncio
import errno
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import anyio
from azure.containerapps.sandbox.aio import SandboxClient, SandboxGroupClient
from azure.containerapps.sandbox.models import ExecResult, Sandbox
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
    ServiceRequestError,
)

__all__ = (
    'FakeAzure',
    'FakeCredential',
    'FakeGroupClient',
    'authentication_error',
    'http_error',
)

_setsid_shim_cache: Path | None = None


# Platform-specific helper: creates a shim on macOS and returns None on Linux where `setsid` is installed.
def _setsid_shim_dir() -> Path | None:  # pragma: lax no cover
    """Return a directory containing a real Python `setsid` shim on POSIX hosts that lack `setsid` (e.g. macOS)."""
    global _setsid_shim_cache
    if shutil.which('setsid') is not None:
        return None
    if _setsid_shim_cache is None or not (_setsid_shim_cache / 'setsid').exists():
        directory = Path(tempfile.mkdtemp(prefix='pydantic-ai-setsid-'))
        shim = directory / 'setsid'
        shim.write_text(
            f'#!{sys.executable}\n'
            'import os, sys\n'
            'args = sys.argv[1:]\n'
            "if args and args[0] == '-f':\n"
            '    args = args[1:]\n'
            '    if os.fork() > 0:\n'
            '        os._exit(0)\n'
            'os.setsid()\n'
            'os.execvp(args[0], args)\n'
        )
        shim.chmod(0o755)
        _setsid_shim_cache = directory
    return _setsid_shim_cache


def http_error(status: int, message: str) -> HttpResponseError:
    """An `HttpResponseError` with a status code, as the SDK raises for a refusal it does not map to its own type."""
    error = HttpResponseError(message=message)
    error.status_code = status
    return error


def authentication_error() -> ClientAuthenticationError:
    """A 403 `ClientAuthenticationError`, as Azure raises for rejected credentials or a missing RBAC role."""
    error = ClientAuthenticationError(message='Operation returned an invalid status code (Forbidden)')
    error.status_code = 403
    return error


def _os_error(error: OSError, operation: str, path: str) -> HttpResponseError:
    if error.errno == errno.ENOENT:
        return ResourceNotFoundError(message=f'{operation} {path}: no such file or directory')
    reason = os.strerror(error.errno).lower() if error.errno is not None else str(error)
    return http_error(400, f'{operation} {path}: {reason}')


@dataclass
class FakeSandboxState:
    """One sandbox in the fake group."""

    id: str
    create_kwargs: dict[str, object]
    labels: dict[str, str] = field(default_factory=dict[str, str])
    state: str = 'Running'
    # Optional sequence of states yielded on successive `get()` calls before settling on `state`.
    pending_states: list[str] = field(default_factory=list[str])
    resumes: int = 0
    running: set[anyio.CancelScope] = field(default_factory=set[anyio.CancelScope])
    """The `exec` calls in flight, which deleting the sandbox ends."""


_MARKER = 'PYDANTIC_AI_FAKE_AZURE_SANDBOX'
"""Set in every process a fake sandbox starts, so deleting the sandbox can kill them on Linux."""


# Linux-only `/proc` cleanup in the fake; macOS has no `/proc`.
def _kill_processes(sandbox_id: str) -> None:  # pragma: lax no cover
    marker = f'{_MARKER}={sandbox_id}'.encode()
    proc = Path('/proc')
    for entry in proc.iterdir() if proc.is_dir() else ():
        try:
            if entry.name.isdigit() and marker in (entry / 'environ').read_bytes().split(b'\0'):
                os.kill(int(entry.name), signal.SIGKILL)
        except OSError:
            pass


@dataclass
class FakeAzure:
    """The fake sandbox group, and the control surface tests use to steer it."""

    root: Path
    sandboxes: dict[str, FakeSandboxState] = field(default_factory=dict[str, FakeSandboxState])
    groups: list[FakeGroupClient] = field(default_factory=list['FakeGroupClient'])
    credentials: list[FakeCredential] = field(default_factory=list['FakeCredential'])
    deleted: list[str] = field(default_factory=list[str])
    errors: dict[str, list[BaseException]] = field(default_factory=dict[str, list[BaseException]])
    """Exceptions a call raises before it does anything, by method name, first in first out."""
    path: str | None = None
    """`PATH` for commands, standing in for an image's own tools; `None` keeps the host's (plus setsid shim)."""
    initial_states: list[str] = field(default_factory=list[str])
    """Optional transient states (e.g. `['Creating']`) a newly created sandbox passes through before `Running`."""
    not_running_rejections: int = 0
    """Count of 409 refusals raised because an operation hit a non-running sandbox without resuming first."""

    def fail(self, method: str, *errors: BaseException) -> None:
        self.errors.setdefault(method, []).extend(errors)

    def raise_queued(self, method: str) -> None:
        if queued := self.errors.get(method):
            raise queued.pop(0)

    def add(self, state: str = 'Running', *, pending_states: list[str] | None = None) -> str:
        """Add a sandbox created elsewhere, and return its id."""
        sandbox_id = f'sbx-{uuid.uuid4().hex[:12]}'
        self.sandboxes[sandbox_id] = FakeSandboxState(
            sandbox_id, {}, state=state, pending_states=list(pending_states or ())
        )
        return sandbox_id

    def group(self) -> FakeGroupClient:
        return FakeGroupClient(self)

    def group_factory(self, endpoint: str, credential: object, **kwargs: object) -> FakeGroupClient:
        """Stands in for `SandboxGroupClient` where the backend builds one from the environment."""
        self.raise_queued('SandboxGroupClient')
        return FakeGroupClient(self, endpoint=endpoint, credential=credential, settings=kwargs)

    def credential_factory(self) -> FakeCredential:
        """Stands in for `DefaultAzureCredential`."""
        credential = FakeCredential()
        self.credentials.append(credential)
        return credential


class FakeCredential:
    def __init__(self) -> None:
        self.closed = False
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class FakeGroupClient(SandboxGroupClient):
    def __init__(
        self,
        fake: FakeAzure,
        *,
        endpoint: str = 'https://management.fake.azuredevcompute.io',
        credential: object = None,
        settings: dict[str, object] | None = None,
    ) -> None:
        self._fake = fake
        self.endpoint = endpoint
        self.credential = credential
        self.settings = settings or {}
        self.closed = False
        self.close_calls = 0
        fake.groups.append(self)

    async def create_sandbox(self, *, labels: dict[str, str] | None = None, **kwargs: object) -> SandboxClient:
        await anyio.lowlevel.checkpoint()
        self._fake.raise_queued('create_sandbox')
        sandbox_id = f'sbx-{uuid.uuid4().hex[:12]}'
        recorded = dict(kwargs)
        if labels is not None:
            recorded['labels'] = labels
        self._fake.sandboxes[sandbox_id] = FakeSandboxState(
            sandbox_id,
            recorded,
            labels=dict(labels) if labels is not None else {},
            pending_states=list(self._fake.initial_states),
        )
        return self.get_sandbox_client(sandbox_id)

    def get_sandbox_client(self, sandbox_id: str, **kwargs: object) -> FakeSandboxClient:
        return FakeSandboxClient(self._fake, sandbox_id, group=self)

    def list_sandboxes(self, *, labels: dict[str, str] | None = None, **kwargs: object) -> AsyncIterator[Sandbox]:  # pyright: ignore[reportIncompatibleMethodOverride]
        async def _iter() -> AsyncIterator[Sandbox]:
            self._fake.raise_queued('list_sandboxes')
            for state in self._fake.sandboxes.values():
                if not labels or all(state.labels.get(k) == v for k, v in labels.items()):
                    yield Sandbox({'id': state.id, 'state': state.state})

        return _iter()

    async def delete_sandbox(self, sandbox_id: str, **kwargs: object) -> None:
        await anyio.lowlevel.checkpoint()
        self._fake.raise_queued('delete_sandbox')
        state = self._fake.sandboxes.pop(sandbox_id, None)
        if state is None:
            raise ResourceNotFoundError(message=f'sandbox {sandbox_id} not found')
        for scope in state.running:
            scope.cancel()
        _kill_processes(sandbox_id)
        self._fake.deleted.append(sandbox_id)

    async def close(self) -> None:
        self.close_calls += 1
        self._fake.raise_queued('close')
        self.closed = True


class FakeSandboxClient(SandboxClient):
    def __init__(self, fake: FakeAzure, sandbox_id: str, *, group: FakeGroupClient | None = None) -> None:
        self._fake = fake
        self._sandbox_id = sandbox_id
        self._group = group

    def _state(self) -> FakeSandboxState:
        state = self._fake.sandboxes.get(self._sandbox_id)
        if state is None:
            raise ResourceNotFoundError(message=f'sandbox {self._sandbox_id} not found')
        return state

    def _running(self, method: str) -> None:
        self._fake.raise_queued(method)
        if self._state().state != 'Running':
            self._fake.not_running_rejections += 1
            # The service words the refusal differently for `exec` and for file calls; only the code is the same.
            detail = (
                f"Sandbox '{self._sandbox_id}' is not in Running state"
                if method == 'exec'
                else 'Sandbox is not running'
            )
            raise http_error(409, f'(SandboxNotRunning) {detail}\nCode: SandboxNotRunning\nMessage: {detail}')

    async def get(self, **kwargs: object) -> Sandbox:
        await anyio.lowlevel.checkpoint()
        self._fake.raise_queued('get')
        state = self._state()
        return Sandbox({'id': state.id, 'state': state.state})

    async def ensure_running(self, *, timeout: int = 300, **kwargs: object) -> None:
        await anyio.lowlevel.checkpoint()
        self._fake.raise_queued('ensure_running')
        state = self._state()
        reported = state.pending_states.pop(0) if state.pending_states else state.state
        if reported == 'Running':
            return
        if reported in ('Suspended', 'Stopped', 'Idle'):
            state.state = 'Running'
            state.resumes += 1
            return
        if reported in ('Deleting', 'Failed'):
            raise RuntimeError(f"Sandbox {state.id} is in '{reported}' state and cannot be resumed.")
        raise RuntimeError(f"Sandbox {state.id} is in unexpected state '{reported}'.")

    async def exec(self, command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
        self._running('exec')
        state = self._state()
        env = {**os.environ, _MARKER: self._sandbox_id}
        if self._fake.path is not None:
            env['PATH'] = self._fake.path
        # Only macOS needs the `setsid` shim; Linux has `setsid` on PATH.
        elif (shim_dir := _setsid_shim_dir()) is not None:  # pragma: lax no cover
            env['PATH'] = f'{shim_dir}:{env.get("PATH", "")}'
        with anyio.CancelScope() as scope:
            state.running.add(scope)
            proc = await asyncio.create_subprocess_exec(
                '/bin/sh',
                '-c',
                command,
                cwd=working_directory or self._fake.root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
            try:
                stdout, stderr = await proc.communicate()
                return ExecResult(
                    exit_code=proc.returncode or 0,
                    stdout=stdout.decode(errors='replace'),
                    stderr=stderr.decode(errors='replace'),
                    execution_time_ms=0,
                )
            except BaseException:
                # Kill the whole fake-exec process group (e.g. a `sleep` holding stdout/stderr) and drain pipes so
                # cancelled tests never leak `ResourceWarning: unclosed transport` on older anyio / Python 3.14.
                with anyio.CancelScope(shield=True):
                    if proc.returncode is None:  # pragma: no branch
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        # Process group may already have exited between the check and `killpg`.
                        except ProcessLookupError:  # pragma: lax no cover
                            pass
                    await proc.communicate()
                raise
            finally:
                state.running.discard(scope)
        raise ResourceNotFoundError(message=f'sandbox {self._sandbox_id} not found')

    async def read_file(self, path: str, *, container_name: str | None = None, **kwargs: object) -> bytes:
        await anyio.lowlevel.checkpoint()
        self._running('read_file')
        try:
            return Path(path).read_bytes()
        except OSError as error:
            raise _os_error(error, 'open', path) from None

    async def write_file(
        self,
        path: str,
        content: str | bytes | IO[bytes],
        *,
        create_dirs: bool = True,
        mode: str | None = None,
        container_name: str | None = None,
        **kwargs: object,
    ) -> None:
        await anyio.lowlevel.checkpoint()
        self._running('write_file')
        data = (
            content.encode() if isinstance(content, str) else content if isinstance(content, bytes) else content.read()
        )
        if Path(path).is_symlink():
            raise http_error(
                400,
                f'gRPC error writing file {path}: invalid path: failed to create file {path}: '
                'too many levels of symbolic links',
            )
        if Path(path).exists() and not Path(path).is_file() and not Path(path).is_dir():
            raise ServiceRequestError('Server disconnected')
        try:
            # The backend always passes `create_dirs=True`.
            if create_dirs:  # pragma: no branch
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(data)
        except OSError as error:
            raise _os_error(error, 'open', path) from None
