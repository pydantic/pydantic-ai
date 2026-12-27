"""Lazy Agent37 workspace backed by the instance's exec API."""

from __future__ import annotations

import json
import logging
import posixpath
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

import anyio
from pydantic import JsonValue

from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._workspace_provider import (
    check_env,
    check_provider,
    check_timeout,
    check_working_dir,
    command_argv,
    new_create_name,
    run_to_completion,
    running_on_asyncio,
    stop_shielded,
)

from ._api import Agent37API, CommandNotStartedError, check_command_size, check_instance_id
from ._files import Agent37Files
from ._runner import RUNNER

if TYPE_CHECKING:
    import httpx2

PROVIDER = 'agent37'
logger = logging.getLogger(__name__)
# https://www.agent37.com/docs/agents-api/instances/object#statuses
# Exec can wake a sleeper. A stopping instance needs an explicit start once it stops.
_READY = frozenset({'running', 'sleeping'})
_PENDING = frozenset({'provisioning', 'starting', 'restarting', 'updating', 'waking'})


@dataclass(frozen=True, kw_only=True)
class CreateOptions:
    """The provider options that apply only to a freshly created instance."""

    metadata: Mapping[str, JsonValue] | None = None
    auto_sleep: bool = False
    idle_timeout_seconds: int | None = None
    auto_delete_seconds: int | None = None

    def __post_init__(self) -> None:
        # Agent37 create request fields: https://www.agent37.com/docs/agents-api/instances/create#request-body
        if self.idle_timeout_seconds is not None and (
            not self.auto_sleep
            or type(self.idle_timeout_seconds) is not int
            or not 300 <= self.idle_timeout_seconds <= 259200
        ):
            raise ValueError('`idle_timeout_seconds` requires `auto_sleep=True` and an integer from 300 to 259200.')
        if self.auto_delete_seconds is not None and (
            type(self.auto_delete_seconds) is not int or not 3600 <= self.auto_delete_seconds <= 31536000
        ):
            raise ValueError('`auto_delete_seconds` must be an integer from 3600 to 31536000 or None.')

    def body(self) -> dict[str, object]:
        """The base template runs shell commands without a managed budget or instance environment."""
        # https://www.agent37.com/docs/agents-api/templates#system-catalog
        body: dict[str, object] = {'template': 'agent37-base', 'auto_sleep': self.auto_sleep}
        if self.metadata is not None:
            body['metadata'] = dict(self.metadata)
        if self.idle_timeout_seconds is not None:
            body['idle_timeout_seconds'] = self.idle_timeout_seconds
        if self.auto_delete_seconds is not None:
            body['auto_delete_seconds'] = self.auto_delete_seconds
        return body


class Agent37SandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem):
    """An Agent37 instance with a command-backed filesystem.

    Wrap the backend in [`Workspace`][pydantic_ai.workspaces.Workspace] for filesystem operations
    and relative path handling. The first operation prepares a fresh instance or attaches by
    reference. When you're finished with the workspace, delete its instance with `Agent37Sandbox.destroy(ref)`.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
        working_dir: str | None = None,
        ref: WorkspaceRef | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
        auto_sleep: bool = False,
        idle_timeout_seconds: int | None = None,
        auto_delete_seconds: int | None = None,
    ) -> None:
        """Configure the backend without contacting Agent37."""
        check_working_dir(working_dir)
        if ref is not None:
            check_provider(ref, PROVIDER)
            check_instance_id(ref.id)
        self._api = Agent37API(api_key, http_client)
        self._working_dir = working_dir
        self._ref = ref
        self._create = ref is None
        self._create_key: str | None = None
        self._body = CreateOptions(
            metadata=metadata,
            auto_sleep=auto_sleep,
            idle_timeout_seconds=idle_timeout_seconds,
            auto_delete_seconds=auto_delete_seconds,
        ).body()
        self._cwd: str | None = None
        self._lock = anyio.Lock()
        self._files = Agent37Files(self, self._execute)

    @property
    def ref(self) -> WorkspaceRef | None:
        """The instance reference, set as soon as Agent37 returns the provisioned ID."""
        return self._ref

    async def _provision(self) -> str:
        self._create_key = self._create_key or new_create_name()
        instance = await self._api.instance(key=self._create_key, body=self._body)
        self._ref = WorkspaceRef(provider=PROVIDER, id=instance['id'])
        return instance['status']

    async def working_dir(self) -> str:
        """Return the canonical remote directory, preparing the workspace on first use."""
        async with self._lock:
            if self._cwd is not None:
                return self._cwd
            status = await self._attach_or_create()
            assert self._ref is not None
            await self._wait_ready(self._ref.id, status)
            directory = shlex.quote(self._working_dir) if self._working_dir is not None else '"$HOME"'
            setup = f'mkdir -p -- {directory} && ' if self._create and self._working_dir is not None else ''
            result = await self._api.execute(self._ref.id, f'{setup}cd -- {directory} && pwd -P', name=uuid4().hex)
            cwd = result.stdout.removesuffix('\n')
            if result.exit_code != 0 or not posixpath.isabs(cwd):
                raise WorkspaceError('Could not open the configured working directory in the Agent37 instance.')
            self._cwd = cwd
            return cwd

    async def _wait_ready(self, instance_id: str, status: str) -> None:
        with anyio.move_on_after(120) as scope:
            while status in _PENDING:
                await anyio.sleep(1)
                status = (await self._api.instance(id=instance_id))['status']
        if scope.cancelled_caught:
            raise WorkspaceError('The Agent37 instance did not become ready.')
        if status not in _READY:
            raise WorkspaceUnavailableError(f'The Agent37 instance is unavailable (status: {status}).')

    async def _attach_or_create(self) -> str:
        if self._ref is not None:
            return (await self._api.instance(id=self._ref.id))['status']
        # Keep the reference when either AnyIO or native asyncio cancellation races with create.
        if running_on_asyncio():
            return await run_to_completion(self._provision)
        status = None
        with anyio.CancelScope(shield=True):
            status = await self._provision()
        assert status is not None
        return status

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Run a command remotely, raising when Agent37 truncates either output stream."""
        argv = command_argv(command, shell)
        if isinstance(command, str) and '\x00' in command:
            raise ValueError('Command must not contain NUL bytes')
        check_env(env)
        check_timeout(timeout)
        # Validate the outgoing argument size before a first operation provisions a paid instance.
        invocation = uuid4().hex
        overlay: dict[str, str] = dict(env) if env is not None else {}
        args = ['python3', '-I', '-c', RUNNER, invocation]
        check_command_size(shlex.join([*args, json.dumps(('', overlay, argv))]))
        cwd = await self.working_dir()
        assert self._ref is not None
        # ASCII JSON carries POSIX paths with surrogate-escaped bytes through the text-only API.
        launch = shlex.join([*args, json.dumps((cwd, overlay, argv))])
        check_command_size(launch)
        stop = shlex.join(args)
        try:
            with anyio.fail_after(timeout):
                return await self._execute(launch, name=invocation)
        except (CommandNotStartedError, WorkspaceOutputLimitError, WorkspaceUnavailableError):
            raise
        except (WorkspaceError, TimeoutError, anyio.get_cancelled_exc_class()) as error:
            await stop_shielded(lambda: self._stop(stop))
            if isinstance(error, TimeoutError) and not isinstance(error, WorkspaceTimeoutError):
                raise WorkspaceTimeoutError('The Agent37 command timed out. It may still be running.') from None
            raise

    async def _execute(self, command: str, *, name: str | None = None) -> CommandResult:
        assert self._ref is not None
        result = await self._api.execute(self._ref.id, command, name=name or uuid4().hex)
        # Deleting an instance during exec can return HTTP 200 with exit 137, just like a killed child.
        if result.exit_code == 137:
            try:
                await self._api.instance(id=self._ref.id)
            except WorkspaceUnavailableError:
                raise
            except WorkspaceError:
                pass  # An inconclusive probe must not discard a completed command.
        return result

    async def read_bytes(self, path: str) -> bytes:
        return await self._files.read_bytes(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        """Write bytes atomically. A large file is sent as pieces, several at a time."""
        await self._files.write_bytes(path, data)

    async def stat(self, path: str) -> FileEntry:
        return await self._files.stat(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        return await self._files.list_dir(path)

    async def make_dir(self, path: str) -> None:
        await self._files.make_dir(path)

    async def remove(self, path: str) -> None:
        await self._files.remove(path)

    async def exists(self, path: str) -> bool:
        return await self._files.exists(path)

    async def _stop(self, command: str) -> None:
        assert self._ref is not None
        try:
            result = await self._api.execute(self._ref.id, command, name=uuid4().hex, timeout=1.5)
            if result.exit_code != 0:
                raise WorkspaceError('The Agent37 supervisor did not acknowledge the stop.')
        except WorkspaceError:
            logger.warning('Could not signal the command supervisor in Agent37 instance %s.', self._ref.id)
