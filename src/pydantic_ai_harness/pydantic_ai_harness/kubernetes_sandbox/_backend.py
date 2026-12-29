"""A [kubernetes-sigs/agent-sandbox](https://github.com/kubernetes-sigs/agent-sandbox) sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

SDK assumptions verified 2026-11-02 against `k8s-agent-sandbox` 1.0.9, sandboxd from agent-sandbox
v1.0.7, and a kind cluster running the v1.0.7 controller, re-checked 2026-11-09 against SDK 1.0.10 and
the v1.0.10 controller, and 2026-11-15 against SDK 1.0.11 and sandboxd v1.0.11 (only `get_sandbox`
changed, below):

* `AsyncSandboxClient.create_sandbox` claims a sandbox from a `SandboxWarmPool` under the claim
  name it is given and waits until it is Ready; it deletes only claims it named itself when that
  fails, so the backend deletes the claims it names. `get_sandbox` attaches to a claim by name, fails
  at once for a claim that does not exist (since 1.0.11), and raises `SandboxNotFoundError` for any
  failed lookup;
* `client.k8s_helper.get_sandbox_claim` and `get_sandbox` return `None` only for a 404, and
  `delete_sandbox_claim` ignores only a 404; `resolve_sandbox_name` reads the name of the Sandbox a
  claim binds from the claim's status;
* `AsyncSandbox.commands.start()` runs a string under `/bin/sh -c` over sandboxd's streaming
  `ProcessService.Start`, reached over a `kubectl port-forward` or an in-cluster address depending
  on the connection config, and sends the config's `auth_token`. It restarts a port-forward that
  died before each command, and re-raises gRPC errors as `RuntimeError`;
* closing the handle cancels the call, which SIGKILLs the command's process group (a `setsid` child
  may survive, which the workspace protocol allows); a command killed by signal n exits 128+n;
* sandboxd runs commands in its `--root-dir` (`/workspace` by default), and when a background child
  keeps stdout open, ends the stream about 5 seconds after the command exits;
* deleting a claim deletes its Sandbox, then its pod: sandboxd passes the pod's SIGTERM on to the
  commands it runs and reports them as exiting 143. A deleted pod whose claim remains is recreated.
  A pod that ends on its own, such as an evicted one, is not (see `_SandboxResource`).

Re-check these before changing the integration.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import re
import shlex
import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal, TypeAlias, get_args

import anyio
from pydantic import BaseModel, Field

from pydantic_ai.workspaces import (
    CommandResult,
    SupportsCommands,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._workspace_provider import (
    EXEC_SCRIPT,
    absolute_path,
    check_env_types,
    check_provider,
    check_timeout,
    command_argv,
    lifecycle_span,
    require_asyncio,
    run_to_completion,
)
from pydantic_ai_harness.computer_use import Display, SupportsDisplay
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.computer_use._x11 import DISPLAY, x11_display

try:
    # The `grpc` extra, which the SDK imports only when it first runs a command.
    importlib.import_module('grpc')
    from k8s_agent_sandbox.async_sandbox import AsyncSandbox
    from k8s_agent_sandbox.async_sandbox_client import AsyncSandboxClient
    from k8s_agent_sandbox.commands.async_command_executor import AsyncCommandExecutor
    from k8s_agent_sandbox.constants import TERMINAL_CLAIM_READY_REASONS
    from k8s_agent_sandbox.exceptions import (
        SandboxClaimFailedError,
        SandboxNotFoundError,
        SandboxWarmPoolNotFoundError,
    )
    from k8s_agent_sandbox.models import (
        ProcessExitEvent,
        SandboxdInClusterConnectionConfig,
        SandboxdPodTunnelConnectionConfig,
    )
except ImportError as _import_error:
    raise ImportError('Install `pydantic-ai-harness[kubernetes]` to use KubernetesSandbox.') from _import_error

logger = logging.getLogger(__name__)

PROVIDER = 'kubernetes'

DEFAULT_SANDBOX_TIMEOUT = 24 * 60 * 60

_ASYNCIO_ONLY = (
    'Kubernetes sandbox needs the asyncio event loop: the agent-sandbox SDK runs its calls on asyncio tasks.'
)

_API_SERVER_TIMEOUT = 10
"""Seconds to wait for one API server request: to delete a claim that never became Ready or that
`destroy` names, or to say whether a sandbox whose command failed still exists. The SDK's API client
sets no timeout of its own, so a stalled request would otherwise wait forever."""

_READY_TIMEOUT = 180
"""Seconds a new claim may take to become Ready, passed to the SDK; its own default."""

_ACQUIRE_TIMEOUT = _READY_TIMEOUT + _API_SERVER_TIMEOUT
"""Seconds claiming or attaching may take: a claim's readiness wait plus the request that creates it."""

_SETUP_TIMEOUT = 60.0
"""Seconds `working_dir()` waits for `pwd -P`, so a wedged pod or stalled tunnel fails instead of hanging."""

# Output is collected in this process, so `yes` or a large `cat` stops at the cap instead of growing
# it. sandboxd's own output limits cover only its unary `Execute` RPCs, not the streaming `Start`
# that `commands.start()` uses (https://github.com/kubernetes-sigs/agent-sandbox/pull/2117).
_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
_OUTPUT_PREVIEW_BYTES = 64 * 1024

ConnectionMode = Literal['port-forward', 'in-cluster-service', 'in-cluster-pod-ip']
"""How the client reaches a sandbox's sandboxd: a `kubectl port-forward` to the pod (from outside the
cluster), or directly from inside the cluster through the sandbox's Service or its pod IP."""

SandboxdConnectionConfig: TypeAlias = SandboxdPodTunnelConnectionConfig | SandboxdInClusterConnectionConfig
"""The SDK's connection configs that reach sandboxd."""

Connection: TypeAlias = ConnectionMode | SandboxdConnectionConfig
"""A connection mode with the SDK's default ports and timeouts, or the SDK's own sandboxd connection config."""


def connection_problem(connection: object) -> str | None:
    """Say what is wrong with a `connection` argument, or return `None` when the SDK reaches sandboxd with it."""
    if isinstance(connection, str):
        if connection in get_args(ConnectionMode):
            return None
        return f'connection must be one of {", ".join(map(repr, get_args(ConnectionMode)))}, got {connection!r}.'
    if isinstance(connection, SandboxdConnectionConfig):
        return None
    return (
        'connection must be a connection mode, a `SandboxdPodTunnelConnectionConfig`, or a '
        f'`SandboxdInClusterConnectionConfig`, got {type(connection).__name__}: commands run through '
        'sandboxd, which the SDK reaches only with those configs.'
    )


def parse_ref(ref: WorkspaceRef) -> tuple[str, str]:
    """Split a `kubernetes` ref id, `<namespace>/<claim name>`."""
    check_provider(ref, PROVIDER)
    namespace, separator, claim_name = ref.id.partition('/')
    if not separator or not namespace or not claim_name or '/' in claim_name:
        raise ValueError(f'a {PROVIDER!r} workspace ref id is `<namespace>/<claim name>`, got {ref.id!r}')
    return namespace, claim_name


_CLAIM_PREFIX = 'pydantic-ai-'
_CLAIM_NAME = re.compile(rf'{_CLAIM_PREFIX}[0-9a-f]{{32}}')
"""The names the backend gives the claims it makes."""


def check_capability_ref(ref: WorkspaceRef, namespace: str) -> None:
    """Refuse a ref that `KubernetesSandbox` did not claim in `namespace`, before anything reaches the cluster.

    A ref in message history can come from a client, and the cluster credentials reach every claim
    they can see, in any namespace. The name is a convention, not proof of origin: anything with
    those credentials can create a claim with such a name, so a ref is still trusted input.
    """
    ref_namespace, claim_name = parse_ref(ref)
    if ref_namespace != namespace or _CLAIM_NAME.fullmatch(claim_name) is None:
        raise ValueError(
            f'KubernetesSandbox only uses claims it made in its namespace {namespace!r}, named '
            f'{_CLAIM_PREFIX!r} and 32 hex digits, got {ref.id!r}. To use another claim, pass '
            "`workspace=KubernetesSandboxBackend(ref=...)` to the run; `workspace='new'` claims a fresh sandbox."
        )


class _Condition(BaseModel):
    type: str
    reason: str | None = None


class _BoundSandbox(BaseModel):
    name: str


class _Status(BaseModel):
    conditions: list[_Condition] = Field(default_factory=list[_Condition])
    sandbox: _BoundSandbox | None = None
    """The Sandbox a claim binds; a Sandbox object has no such field."""

    @property
    def ready_reason(self) -> str | None:
        return next((condition.reason for condition in self.conditions if condition.type == 'Ready'), None)


class _Spec(BaseModel):
    failed_pod_policy: str | None = Field(default=None, alias='failedPodPolicy')


class _SandboxResource(BaseModel):
    """The fields the backend reads from a `Sandbox` or a `SandboxClaim`, whose `Ready` condition forwards it."""

    spec: _Spec = Field(default_factory=_Spec)
    status: _Status = Field(default_factory=_Status)

    @property
    def pod_ended_for_good(self) -> bool:
        # agent-sandbox v1.0.11 and v1.0.15: `computeReadyCondition` reports `PodSucceeded` or `PodFailed` only
        # for a pod that is not being deleted (else `PodTerminating`), and `reconcilePod` replaces an ended pod
        # only when it `Failed` and `spec.failedPodPolicy` is `Recreate`.
        # https://github.com/kubernetes-sigs/agent-sandbox/blob/v1.0.15/controllers/sandbox_controller.go
        reason = self.status.ready_reason
        # A missing or unknown policy is the default, `Retain`.
        return reason == 'PodSucceeded' or (reason == 'PodFailed' and self.spec.failed_pod_policy != 'Recreate')


@dataclass(frozen=True)
class _Session:
    """A sandbox the backend has claimed or attached to, with the parts of its SDK handle that operations use."""

    ref: WorkspaceRef
    sandbox: AsyncSandbox
    commands: AsyncCommandExecutor


class KubernetesSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsDisplay):
    """A sandbox claimed from an agent-sandbox `SandboxWarmPool`, or attached to by its claim.

    Construction does no I/O. Without `ref`, the first operation claims a sandbox from `warm_pool`;
    with one, it attaches to that claim and raises `WorkspaceUnavailableError` if it is gone. The
    backend never deletes the claim; call `KubernetesSandbox.destroy(ref)` or rely on `sandbox_timeout`.

    Commands run through the pod's sandboxd, and file operations run as shell commands, so they see
    the same filesystem. The image needs `/bin/sh` and coreutils.

    Args:
        ref: Identity of an existing claim to attach to on first use, from a previous backend's `ref`.
        warm_pool: The `SandboxWarmPool` a new claim is made from; required without `ref`.
        namespace: Namespace of the warm pool and the claims made from it.
        connection: How commands reach the pod's sandboxd: `'port-forward'` (a `kubectl port-forward`),
            `'in-cluster-pod-ip'` or `'in-cluster-service'`, or an SDK sandboxd connection config.
        sandbox_timeout: Seconds after which a new claim deletes itself, or `None` to keep it until
            `KubernetesSandbox.destroy(ref)`.
        working_dir: Absolute directory commands run in, created on a new claim; an attached claim must
            already have it. `None` runs them in sandboxd's root directory.
        env: Environment variables for every command, under each call's own `env`.
        desktop: Whether the sandbox has a display for
            [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True` for 1280x800, or its
            `(width, height)`. Without root or passwordless `sudo` nothing is installed, so the image needs the
            display's programs, listed under "What the display needs" in the `ComputerUse` docs; otherwise every
            command and file operation raises `WorkspaceUnavailableError` naming what is missing. No port is
            opened for it.
    """

    # File operations don't use sandboxd's file API: it serves only paths under its root and moves
    # any other absolute path under it (`/etc/hosts` reads `/workspace/etc/hosts`). Not tracked upstream yet.

    def __init__(
        self,
        *,
        ref: WorkspaceRef | None = None,
        warm_pool: str | None = None,
        namespace: str = 'default',
        connection: Connection = 'port-forward',
        sandbox_timeout: int | None = DEFAULT_SANDBOX_TIMEOUT,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> None:
        if ref is not None:
            parse_ref(ref)
        elif warm_pool is None:
            raise ValueError('pass `warm_pool` to claim a new sandbox, or `ref` to attach to one')
        if sandbox_timeout is not None and (type(sandbox_timeout) is not int or sandbox_timeout < 1):
            raise ValueError(f'sandbox_timeout must be an integer of at least 1 or None, got {sandbox_timeout!r}')
        check_env_types(env)
        if problem := connection_problem(connection):
            raise ValueError(problem)
        self._ref = ref
        self._warm_pool = warm_pool
        self._namespace = namespace
        if connection == 'port-forward':
            self._connection_config: SandboxdConnectionConfig = SandboxdPodTunnelConnectionConfig()
        elif isinstance(connection, str):
            self._connection_config = SandboxdInClusterConnectionConfig(mode=connection)
        else:
            self._connection_config = connection
        self._sandbox_timeout = sandbox_timeout
        # `None`: sandboxd's `--root-dir`, where it starts every command.
        self._working_dir = absolute_path('working_dir', working_dir)
        # The directory commands start in as the sandbox resolves it (`pwd -P`), read on first use:
        # the protocol reports a canonical path, and a configured one may go through a symlink.
        self._resolved_working_dir: str | None = None
        self._missing_cwd_marker = f'pydantic-ai-missing-working-dir-{uuid.uuid4().hex}'
        # Set on a new claim, as other sandboxes do: commands create `working_dir` until one has entered it.
        # An attached claim must already have it.
        self._working_dir_pending = False
        self._client: AsyncSandboxClient[AsyncSandbox] | None = None
        self._session: _Session | None = None
        self._lock = anyio.Lock()
        # Set while nothing will call `aclose()`: the connection (a `kubectl port-forward` process,
        # with `connection='port-forward'`) then closes when the last operation in flight ends.
        self._close_after_operation = False
        # An `aclose()` that came while operations were in flight; the last of them closes the connection once.
        self._close_requested = False
        self._operations = 0
        self._display = x11_display(
            self._run_argv,
            checked_desktop_size(desktop),
            lambda: f'Kubernetes sandbox {self._ref.id if self._ref else "(not created)"}',
        )
        self._env = {**({'DISPLAY': DISPLAY} if self._display else {}), **(env or {})}

    @property
    def display(self) -> Display | None:
        """The sandbox's desktop, when created with `desktop=True`."""
        return self._display

    @property
    def ref(self) -> WorkspaceRef | None:
        """`WorkspaceRef(provider='kubernetes', id='<namespace>/<claim>')`, or `None` until a claim is made."""
        return self._ref

    async def working_dir(self) -> str:
        if self._resolved_working_dir is None:
            # sandboxd has no API for its root directory, but commands start there (or in `working_dir`).
            result = await self.run(['pwd', '-P'], timeout=_SETUP_TIMEOUT)
            if result.exit_code != 0 or not result.stdout.startswith('/'):
                raise WorkspaceUnavailableError(
                    f'Could not read the sandbox working directory: {result.stderr.strip()}'
                )
            # Only the newline `pwd` adds: a directory's own name may end in one.
            self._resolved_working_dir = result.stdout.removesuffix('\n')
        return self._resolved_working_dir

    async def get_sandbox(self) -> AsyncSandbox:
        """Return the SDK's `AsyncSandbox` handle, claiming or attaching first like any operation.

        The handle's connection belongs to this backend: after `aclose()`, call this again.
        """
        require_asyncio(_ASYNCIO_ONLY)
        async with self._lock:
            return (await self._acquire()).sandbox

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        check_timeout(timeout)
        check_env_types(env)
        argv = command_argv(command, shell)
        require_asyncio(_ASYNCIO_ONLY)
        # One operation, so an `aclose()` while the display starts waits for the command too.
        async with self._operation():
            if self._display is not None:
                # Started first, so a program the command opens shows on the screen.
                await self._display.start()
            return await self._run_argv(argv, env=env or {}, timeout=timeout)

    async def _run_argv(self, argv: list[str], *, env: Mapping[str, str], timeout: float | None) -> CommandResult:
        """Run `argv` without starting the display, as the display's own commands do."""
        # `commands.start()` runs one string under sandboxd's `/bin/sh -c`, so the arguments are quoted
        # into it, as Daytona's backend does. Workaround: sandboxd's `Start` leaves stdin open, where the
        # protocol wants it at EOF, so the exec script redirects it. sandboxd also moves a `cwd` outside its
        # root under the root instead of refusing it, so another directory is entered from the shell. Not
        # tracked upstream yet.
        arguments = argv if self._working_dir is None else [self._working_dir, *argv]
        command_env = {**self._env, **env}
        async with self._operation():
            async with self._lock:
                session = await self._acquire()
            creating = self._working_dir_pending
            script = f'set -- {shlex.join(arguments)}\n' + self._enter_script(creating) + EXEC_SCRIPT
            try:
                result = await self._exec(session, script, command_env, timeout)
            except (WorkspaceTimeoutError, WorkspaceOutputLimitError):
                raise
            except Exception as error:
                await self._raise_if_gone(session, error)
                raise
            if result.exit_code == 125 and not result.stdout and result.stderr == self._missing_cwd_marker:
                if creating:
                    raise WorkspaceError(
                        f'Could not create working_dir {self._working_dir!r} in Kubernetes sandbox '
                        f'{session.ref.id!r}: it could not be created or entered.'
                    )
                raise WorkspaceError(
                    f'working_dir {self._working_dir!r} does not exist in Kubernetes sandbox {session.ref.id!r}. '
                    'Create it there, or pass a working_dir that exists.'
                )
            self._working_dir_pending = False
            if result.exit_code > 128:
                # Deleting a sandbox stops its pod with SIGTERM, and sandboxd reports the command it
                # interrupted as an ordinary exit, 143. A command killed by a signal may be one of those.
                await self._raise_if_gone(session, None)
            return result

    def _enter_script(self, creating: bool) -> str:
        """Shell that enters `working_dir`, the script's first argument, creating it first when `creating`.

        A `working_dir` it cannot enter exits 125 with only the marker on stderr, before the command runs.
        """
        if self._working_dir is None:
            return ''
        make = 'mkdir -p -- "$1" 2>/dev/null; ' if creating else ''
        return f'{make}cd -- "$1" 2>/dev/null || {{ printf %s {self._missing_cwd_marker} >&2; exit 125; }}\nshift\n'

    async def _exec(self, session: _Session, script: str, env: dict[str, str], timeout: float | None) -> CommandResult:
        """Run `script` with the SDK's streaming `commands.start()`, returning its complete output.

        Raises `WorkspaceTimeoutError` with the output that arrived when `timeout` passes, and
        `WorkspaceOutputLimitError` when the output passes 10 MiB. Either way, closing the handle
        cancels the stream, and sandboxd kills the command's process group.
        """
        stdout = bytearray()
        stderr = bytearray()
        # Stays `None` only when the timeout cut the command off: `events()` raises when the stream
        # ends without an exit event.
        result: CommandResult | None = None
        try:
            with anyio.move_on_after(timeout):
                async with await session.commands.start(script, env=env) as handle:
                    async for event in handle.events():
                        if isinstance(event, ProcessExitEvent):
                            result = CommandResult(
                                exit_code=event.exit_code,
                                stdout=stdout.decode(errors='replace'),
                                stderr=stderr.decode(errors='replace'),
                            )
                            continue
                        (stdout if event.type == 'stdout' else stderr).extend(event.data)
                        if len(stdout) + len(stderr) > _MAX_OUTPUT_BYTES:
                            raise WorkspaceOutputLimitError(
                                'Kubernetes sandbox command output exceeded the 10 MiB limit; redirect it to a file and read part of it instead',
                                limit=_MAX_OUTPUT_BYTES,
                                stdout=stdout[:_OUTPUT_PREVIEW_BYTES].decode(errors='replace'),
                                stderr=stderr[:_OUTPUT_PREVIEW_BYTES].decode(errors='replace'),
                            )
        except asyncio.CancelledError:
            # Closing a channel cancels its calls, so another command's lost connection can end this
            # one with a cancellation no one asked for. Raised as the connection error it is.
            task = asyncio.current_task()
            if task is not None and not task.cancelling():
                raise ConnectionError('The connection to sandboxd closed while the command was running') from None
            raise
        if result is None:
            raise WorkspaceTimeoutError(
                f'Command timed out after {timeout:g} seconds',
                stdout=stdout.decode(errors='replace'),
                stderr=stderr.decode(errors='replace'),
            )
        return result

    async def aclose(self) -> None:
        """Close the connection to the sandbox (including a `kubectl port-forward`); the sandbox keeps running."""
        if self._operations:
            # Closing the channel would cancel the commands still using it: the last one closes it.
            self._close_requested = True
            return

        async def detach_and_close() -> None:
            # Check and detach together: an operation may start, and take the session, before this task gets the lock.
            async with self._lock:
                if self._operations:
                    self._close_requested = True
                    return
                client, self._client, self._session = self._client, None, None
            if client is not None:
                await client.close()

        # Also called from a `finally:` after the run was cancelled, where waiting for the lock
        # would raise before anything closed.
        await run_to_completion(detach_and_close)

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[None, None]:
        self._operations += 1
        try:
            yield
        finally:
            self._operations -= 1
            if self._operations == 0:
                close, self._close_requested = self._close_after_operation or self._close_requested, False
                if close and self._client is not None:
                    # Detached before any await, so an operation starting meanwhile opens its own client.
                    client, self._client, self._session = self._client, None, None
                    await run_to_completion(client.close)

    async def _acquire(self) -> _Session:
        """Claim or attach on first use; the caller holds `_lock`, so concurrent first operations share one claim."""
        if self._session is not None:
            return self._session
        acquired: tuple[WorkspaceRef, AsyncSandbox] | None = None
        with lifecycle_span(self, 'kubernetes', attach=self._ref is not None):
            if self._client is None:
                # `cleanup=False`: by default the SDK deletes the claims it created when the interpreter exits,
                # and a backend never destroys its environment; whoever holds the ref does. This also skips the
                # SDK's exit hook that stops `kubectl port-forward` processes, so `aclose()` is what stops them.
                self._client = AsyncSandboxClient(connection_config=self._connection_config, cleanup=False)
            # A cancelled claim is still deleted: `_claim` rolls back under its own shield.
            with anyio.move_on_after(_ACQUIRE_TIMEOUT):
                acquired = await self._claim_or_attach(self._client)
            if acquired is None:
                raise TimeoutError(
                    f'Claiming or attaching to a Kubernetes sandbox did not complete within {_ACQUIRE_TIMEOUT} seconds.'
                )
        ref, sandbox = acquired
        commands = sandbox.commands
        assert commands is not None  # The SDK clears a handle's executor only when the handle is closed.
        self._session = _Session(ref=ref, sandbox=sandbox, commands=commands)
        return self._session

    async def _claim_or_attach(self, client: AsyncSandboxClient[AsyncSandbox]) -> tuple[WorkspaceRef, AsyncSandbox]:
        if self._ref is not None:
            return self._ref, await self._attach(client, self._ref)
        ref, sandbox = await self._claim(client)
        self._ref = ref
        self._working_dir_pending = self._working_dir is not None
        return ref, sandbox

    async def _attach(self, client: AsyncSandboxClient[AsyncSandbox], ref: WorkspaceRef) -> AsyncSandbox:
        """Attach to the claim `ref` names; raise `WorkspaceUnavailableError` only when the API server says it is gone."""
        namespace, claim_name = parse_ref(ref)
        try:
            return await client.get_sandbox(claim_name, namespace=namespace)
        except SandboxNotFoundError as error:
            # Workaround: `get_sandbox` raises `SandboxNotFoundError` for any failed lookup, an
            # unreachable API server too (https://github.com/kubernetes-sigs/agent-sandbox/issues/1785).
            # Only the API server's 404 for the claim, or for the Sandbox it binds, means gone for good,
            # as in `_raise_if_gone`; any other failure propagates for the caller to retry.
            if await client.k8s_helper.get_sandbox_claim(claim_name, namespace) is None:
                raise WorkspaceUnavailableError(f'Kubernetes sandbox {ref.id!r} no longer exists') from error
            sandbox_id = await self._resolve_sandbox_of_claim(client, ref)
            if gone := self._gone_reason(await client.k8s_helper.get_sandbox(sandbox_id, namespace)):
                raise WorkspaceUnavailableError(f'Kubernetes sandbox {ref.id!r} is gone: {gone}') from error
            raise

    async def _resolve_sandbox_of_claim(self, client: AsyncSandboxClient[AsyncSandbox], ref: WorkspaceRef) -> str:
        """The name of the Sandbox the claim `ref` names binds, unless the claim failed for good."""
        namespace, claim_name = parse_ref(ref)
        try:
            return await client.k8s_helper.resolve_sandbox_name(claim_name, namespace, timeout=_API_SERVER_TIMEOUT)
        except SandboxClaimFailedError as claim_error:
            # The claim copies its Sandbox's `Ready` condition and can lag it: a `PodFailed` claim may
            # belong to a pod already being replaced. So for a pod's reason, the Sandbox decides.
            claim = _SandboxResource.model_validate(
                await client.k8s_helper.get_sandbox_claim(claim_name, namespace) or {}
            )
            if claim.status.ready_reason not in TERMINAL_CLAIM_READY_REASONS - {'PodFailed', 'PodSucceeded'}:
                bound = claim.status.sandbox
                found = await client.k8s_helper.get_sandbox(bound.name, namespace) if bound else None
                if self._gone_reason(found) is None:
                    raise
            raise WorkspaceUnavailableError(f'Kubernetes sandbox {ref.id!r} is gone: {claim_error}') from claim_error

    async def _claim(self, client: AsyncSandboxClient[AsyncSandbox]) -> tuple[WorkspaceRef, AsyncSandbox]:
        """Claim a sandbox from the warm pool, deleting the claim if it never becomes Ready."""
        warm_pool = self._warm_pool
        assert warm_pool is not None  # `__init__` requires a ref or a warm pool.
        # Named here rather than by the SDK, so the claim is known whatever ends the claim before it
        # is Ready, and the backend deletes it if it never becomes Ready.
        claim_name = f'{_CLAIM_PREFIX}{uuid.uuid4().hex}'
        ref = WorkspaceRef(provider=PROVIDER, id=f'{self._namespace}/{claim_name}')
        try:
            sandbox = await client.create_sandbox(
                warm_pool,
                namespace=self._namespace,
                claim_name=claim_name,
                shutdown_after_seconds=self._sandbox_timeout,
                sandbox_ready_timeout=_READY_TIMEOUT,
            )
        except BaseException as error:

            async def delete_unready_claim() -> None:
                with anyio.move_on_after(_API_SERVER_TIMEOUT) as scope:
                    try:
                        await client.k8s_helper.delete_sandbox_claim(claim_name, self._namespace)
                    except Exception:
                        logger.warning('Could not delete Kubernetes sandbox claim %s', ref.id, exc_info=True)
                if scope.cancelled_caught:
                    # The ref is not stored, so this is where the claim can still be found.
                    logger.warning(
                        'The API server did not delete Kubernetes sandbox claim %s within %g seconds',
                        ref.id,
                        _API_SERVER_TIMEOUT,
                    )

            # Not a bare shield: a native `Task.cancel()` gets through one, and a second could cut the delete short.
            await run_to_completion(delete_unready_claim)
            if isinstance(error, SandboxWarmPoolNotFoundError | SandboxClaimFailedError):
                raise WorkspaceUnavailableError(
                    f'Could not claim a sandbox from warm pool {warm_pool!r}: {error}'
                ) from error
            raise
        # Logged at claim time, so the claim can be found whatever ends the run before its ref is stored.
        logger.info('Claimed Kubernetes sandbox %s', ref.id)
        return ref, sandbox

    @staticmethod
    def _gone_reason(sandbox: object | None) -> str | None:
        """Why the Sandbox object read from the API server, `None` for a 404, is gone for good, if it is."""
        if sandbox is None:
            return 'its Sandbox was deleted'
        if _SandboxResource.model_validate(sandbox).pod_ended_for_good:
            return 'its pod ended and is not being replaced'
        return None

    async def _raise_if_gone(self, session: _Session, error: Exception | None) -> None:
        """Raise `WorkspaceUnavailableError` if the sandbox is gone; otherwise return, leaving the outcome as it is."""
        # A lost connection looks the same whether the pod was deleted or the network blinked, so
        # ask the API server. A deleted Sandbox is gone for good, and so is one whose pod ended and is
        # not replaced. Anything else, such as a deleted pod the controller is recreating, comes back,
        # so its failure is one durable engines may retry.
        # The helper's `None` for a 404 is the same check `status()` makes, without its status strings.
        sandbox = session.sandbox
        gone: str | None = None
        with anyio.move_on_after(_API_SERVER_TIMEOUT, shield=True) as scope:
            try:
                gone = self._gone_reason(await sandbox.k8s_helper.get_sandbox(sandbox.sandbox_id, sandbox.namespace))
            except Exception:
                logger.warning(
                    'Could not ask the API server whether Kubernetes sandbox %s still exists',
                    session.ref.id,
                    exc_info=True,
                )
        if scope.cancelled_caught:
            logger.warning(
                'The API server did not say within %g seconds whether Kubernetes sandbox %s exists',
                _API_SERVER_TIMEOUT,
                session.ref.id,
            )
        if gone:
            raise WorkspaceUnavailableError(f'Kubernetes sandbox {session.ref.id!r} is gone: {gone}') from error


async def destroy_sandbox(ref: WorkspaceRef) -> None:
    """Delete the claim a ref names, and with it the sandbox; a claim that is already gone returns quietly."""
    namespace, claim_name = parse_ref(ref)
    require_asyncio(_ASYNCIO_ONLY)
    # Talks only to the API server, so the connection config is never used.
    client: AsyncSandboxClient[AsyncSandbox] = AsyncSandboxClient(
        connection_config=SandboxdPodTunnelConnectionConfig(), cleanup=False
    )
    try:
        # Workaround: `AsyncSandboxClient.delete_sandbox` logs and swallows every error, so a failed
        # delete would look like success. The SDK's Kubernetes helper ignores only a 404. Use
        # `delete_sandbox` once it raises (https://github.com/kubernetes-sigs/agent-sandbox/pull/1856).
        with anyio.move_on_after(_API_SERVER_TIMEOUT) as deadline:
            await client.k8s_helper.delete_sandbox_claim(claim_name, namespace)
        if deadline.cancelled_caught:
            raise TimeoutError(
                f'The API server did not delete Kubernetes sandbox {ref.id!r} within {_API_SERVER_TIMEOUT} seconds.'
            )
    finally:
        await run_to_completion(client.close)
