"""Workspace calls as one durable operation.

Inside a durable container, [`RunContext.workspace`][pydantic_ai.tools.RunContext.workspace] is a
`DurableWorkspace`: every call made in workflow code (capability hooks, output functions,
`result.workspace`) runs as the durability capability's workspace operation, so it is journaled and
never repeated on replay. Inside a durable unit (a tool, a `@durable_operation`) calls go straight to
the workspace, rebuilt from the run's `WorkspaceRef`.

An `ensure` call runs first, once per run: it creates or attaches to the environment and journals its
ref and working directory, so every later unit, parallel tools included, reattaches to that one
environment. Errors a workspace is expected to raise cross as data and are re-raised with their
original type, so a hook can catch them and the engine only retries infrastructure failures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Never, TypeAlias, assert_never, cast

import anyio
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from pydantic_ai._run_context import get_current_run_context
from pydantic_ai.capabilities.abstract import (
    AbstractCapability,
    CapabilityOrdering,
    DurableTraits,
    WrapRunHandler,
    select_workspace,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    Workspace,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
    WrapperWorkspace,
)

from .._run_context import in_durable_unit
from ._operation import CacheIdentity, CapabilityOperationId

if TYPE_CHECKING:
    from ._base import BaseDurabilityCapability
    from ._spec import DurabilityEngineSpec

__all__ = ('DurableWorkspace',)

WORKSPACE_OPERATION_ID = CapabilityOperationId('workspace', operation='call')
"""The persisted identity of the workspace operation, named and configured like a capability operation."""

# Base64 for `bytes`: Temporal's payload converter serializes by runtime type, ignoring annotations.
_BYTES_CONFIG = ConfigDict(ser_json_bytes='base64', val_json_bytes='base64')

WorkspaceMethod: TypeAlias = Literal[
    'ensure',
    'run',
    'read_bytes',
    'write_bytes',
    'stat',
    'list_dir',
    'make_dir',
    'remove',
    'move',
    'copy',
    'exists',
    'realpath',
]


@pydantic_dataclass(frozen=True, kw_only=True, config=_BYTES_CONFIG)
class WorkspaceCallError:
    """An expected workspace error, carried as data so the unit succeeds and the caller re-raises it."""

    type: str
    message: str
    stdout: str = ''
    stderr: str = ''
    limit: int | None = None
    errno: int | None = None
    strerror: str | None = None
    filename: str | None = None
    filename2: str | None = None
    encoding: str | None = None
    object: str | None = None
    start: int | None = None
    end: int | None = None
    reason: str | None = None


@pydantic_dataclass(frozen=True, kw_only=True, config=_BYTES_CONFIG)
class WorkspaceCallResult:
    """The journaled outcome of a call: the field for the method's return shape, or the error."""

    data: bytes = b''
    text: str = ''
    flag: bool = False
    entries: list[FileEntry] = field(default_factory=list[FileEntry])
    command: CommandResult | None = None
    ref: WorkspaceRef | None = None
    error: WorkspaceCallError | None = None


@pydantic_dataclass(frozen=True, kw_only=True, config=_BYTES_CONFIG)
class WorkspaceCall:
    """One `Workspace` method call: the method and the arguments it takes."""

    method: WorkspaceMethod
    path: str = ''
    destination: str = ''
    """Where `move` and `copy` put `path`."""
    data: bytes = b''
    command: WorkspaceCommand = ''
    shell: bool = False
    env: dict[str, str] | None = None
    timeout: float | None = None
    cwd: str | None = None

    async def execute(self, workspace: Workspace) -> WorkspaceCallResult:
        match self.method:
            case 'ensure':
                # `working_dir()` is the one operation every backend has, and it creates or attaches;
                # the ref is read afterwards because a fresh environment only then has one.
                working_dir = await workspace.working_dir()
                if workspace.ref is None:
                    raise UserError(
                        'The workspace backend completed an operation without reporting a `WorkspaceRef`. Under '
                        'durable execution a backend must report its `ref` once an operation has completed, so '
                        'every durable unit can reattach to the same environment.'
                    )
                return WorkspaceCallResult(text=working_dir, ref=workspace.ref)
            case 'run':
                return WorkspaceCallResult(
                    command=await workspace.run(
                        self.command, shell=self.shell, env=self.env, timeout=self.timeout, cwd=self.cwd
                    )
                )
            case 'read_bytes':
                return WorkspaceCallResult(data=await workspace.read_bytes(self.path))
            case 'write_bytes':
                await workspace.write_bytes(self.path, self.data)
                return WorkspaceCallResult()
            case 'stat':
                return WorkspaceCallResult(entries=[await workspace.stat(self.path)])
            case 'list_dir':
                return WorkspaceCallResult(entries=list(await workspace.list_dir(self.path)))
            case 'make_dir':
                await workspace.make_dir(self.path)
                return WorkspaceCallResult()
            case 'remove':
                await workspace.remove(self.path)
                return WorkspaceCallResult()
            case 'move':
                await workspace.move(self.path, self.destination)
                return WorkspaceCallResult()
            case 'copy':
                await workspace.copy(self.path, self.destination)
                return WorkspaceCallResult()
            case 'exists':
                return WorkspaceCallResult(flag=await workspace.exists(self.path))
            case 'realpath':
                return WorkspaceCallResult(text=await workspace.realpath(self.path))
        assert_never(self.method)


@dataclass(frozen=True)
class WorkspaceCallParams:
    """The workspace operation's parameters: the run context, the environment's ref, and the call."""

    run_context: RunContext[Any]
    ref: WorkspaceRef | None
    call: WorkspaceCall
    create_token: str | None = None
    """The replay-stable token an `ensure` that may create an environment carries, or `None`.

    The durability capability's `_replay_stable_token` mints it in workflow code, so every attempt of the
    `ensure` gets the same one, and the unit exposes it to the backend through `workspace_create_token()`.
    A transport that crosses a process boundary carries it only when set, so input without one is unchanged.
    """


class WorkspaceCallCacheIdentity(CacheIdentity[WorkspaceCallParams]):
    def project(self, params: WorkspaceCallParams) -> tuple[object, ...]:
        # Keep run_id last: PrefectOperationBackend reads the tail for its per-run counter.
        # _bind_workspace_operation binds this projection with the WORKSPACE_OPERATION_ID singleton.
        # `create_token` is left out: within one run it follows from the run and the call's position,
        # and leaving it out keeps the identity of a call recorded before it existed.
        return (params.call, params.ref, params.run_context.run_id)


_EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
    WorkspaceReadOnlyError,
    WorkspaceOutputLimitError,
    WorkspaceError,
    FileNotFoundError,
    NotADirectoryError,
    IsADirectoryError,
    PermissionError,
    FileExistsError,
    OSError,
    UnicodeEncodeError,
    NotImplementedError,
    UserError,
    TypeError,
    ValueError,
)
"""Subclasses before their bases: an error crosses as the first of these it is an instance of."""
_EXPECTED_ERRORS_BY_NAME = {error_type.__name__: error_type for error_type in _EXPECTED_ERRORS}


def error_as_data(error: Exception) -> WorkspaceCallError | None:
    """The data form of an error a workspace is expected to raise, or `None` for anything else."""
    error_type = next((error_type for error_type in _EXPECTED_ERRORS if isinstance(error, error_type)), None)
    if error_type is None or (
        error_type is OSError and isinstance(error, (ConnectionError, TimeoutError, InterruptedError, BlockingIOError))
    ):
        # Transient OS failures belong to the engine's retry path, not the journaled result.
        return None
    if isinstance(error, OSError) and not isinstance(error, WorkspaceError):
        return WorkspaceCallError(
            type=error_type.__name__,
            message=str(error),
            errno=error.errno,
            strerror=error.strerror,
            filename=error.filename,
            filename2=error.filename2,
        )
    if isinstance(error, UnicodeEncodeError):
        return WorkspaceCallError(
            type=error_type.__name__,
            message=str(error),
            encoding=error.encoding,
            object=error.object,
            start=error.start,
            end=error.end,
            reason=error.reason,
        )
    if isinstance(error, WorkspaceOutputLimitError):
        return WorkspaceCallError(
            type=error_type.__name__, message=str(error), limit=error.limit, stdout=error.stdout, stderr=error.stderr
        )
    if isinstance(error, WorkspaceTimeoutError):
        return WorkspaceCallError(
            type=error_type.__name__, message=str(error), stdout=error.stdout, stderr=error.stderr
        )
    return WorkspaceCallError(type=error_type.__name__, message=str(error))


def raise_error(error: WorkspaceCallError) -> Never:
    """Re-raise an error that crossed a durable boundary as data, with its original type."""
    error_type = cast(type[Exception], _EXPECTED_ERRORS_BY_NAME[error.type])
    if error_type is WorkspaceOutputLimitError:
        assert error.limit is not None
        raise WorkspaceOutputLimitError(error.message, limit=error.limit, stdout=error.stdout, stderr=error.stderr)
    if error_type is WorkspaceTimeoutError:
        raise WorkspaceTimeoutError(error.message, stdout=error.stdout, stderr=error.stderr)
    if error_type is UnicodeEncodeError:
        assert error.encoding is not None and error.object is not None
        assert error.start is not None and error.end is not None and error.reason is not None
        raise UnicodeEncodeError(error.encoding, error.object, error.start, error.end, error.reason)
    if issubclass(error_type, OSError) and not issubclass(error_type, WorkspaceError):
        if error.errno is None:
            # Some backends raise FileNotFoundError(path), without OS error fields.
            raise error_type(error.message)
        raise error_type(error.errno, error.strerror, error.filename, None, error.filename2)
    raise error_type(error.message)


_create_token: ContextVar[str | None] = ContextVar('_workspace_create_token', default=None)


def workspace_create_token() -> str | None:
    """The replay-stable token of the durable `ensure` running now, or `None` outside one or without a token.

    A backend that names the environment it creates can name it from this token, so a retried `ensure`, in
    another worker included, finds the environment an earlier attempt created instead of creating another.
    """
    return _create_token.get()


async def execute_call(
    workspace: Workspace, call: WorkspaceCall, *, create_token: str | None = None
) -> WorkspaceCallResult:
    """Run a call inside a durable unit; anything outside the error table fails the unit, so the engine retries it."""
    reset = _create_token.set(create_token)
    try:
        return await call.execute(workspace)
    except Exception as error:
        if (data := error_as_data(error)) is None:
            raise
        return WorkspaceCallResult(error=data)
    finally:
        _create_token.reset(reset)


class DurableWorkspace(WrapperWorkspace):
    """The run's workspace inside a durable container: each call from workflow code is a durable operation.

    Outside the container, and inside a durable unit, calls go straight to the wrapped workspace.
    `ref` and `working_dir` report what `ensure` journaled.
    """

    # A call from workflow code is traced where it runs, in the durable unit, so a replay exports nothing again.
    _traces_own_calls = False

    def __init__(self, wrapped: Workspace, *, durability: BaseDurabilityCapability[Any], ctx: RunContext[Any]) -> None:
        super().__init__(wrapped)
        self._durability = durability
        self._ctx = ctx
        self._ref: WorkspaceRef | None = None
        self._working_dir: str | None = None
        self._ensure_lock = anyio.Lock()
        self._owner_container_id: str | None = durability._execution_container_id()  # pyright: ignore[reportPrivateUsage]

    @property
    def ref(self) -> WorkspaceRef | None:
        return self._ref if self._ref is not None else self.wrapped.ref

    @property
    def backend(self) -> WorkspaceBackend:
        if self._in_container():
            raise UserError(
                '`workspace.backend` is not available in durable workflow code: calling the provider backend '
                f'directly would bypass the {self._durability.engine_name} {self._durability.durable_unit_plural} '
                'that make workspace operations durable. Use the `Workspace` methods instead, or reach the '
                f'backend from a tool, which runs inside {self._durability.durable_unit_noun}.'
            )
        return super().backend

    def _in_container(self) -> bool:
        return self._durability.in_durable_context and not in_durable_unit()

    async def working_dir(self) -> str:
        if self._working_dir is None and not self._in_container():
            return await self.wrapped.working_dir()
        await self._ensure()
        assert self._working_dir is not None
        return self._working_dir

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        if not self._in_container():
            return await self.wrapped.run(command, shell=shell, env=env, timeout=timeout, cwd=cwd)
        call = WorkspaceCall(
            method='run', command=command, shell=shell, env=dict(env) if env else None, timeout=timeout, cwd=cwd
        )
        result = (await self._call(call)).command
        assert result is not None
        return result

    async def read_bytes(self, path: str) -> bytes:
        if not self._in_container():
            return await self.wrapped.read_bytes(path)
        return (await self._call(WorkspaceCall(method='read_bytes', path=path))).data

    async def write_bytes(self, path: str, data: bytes) -> None:
        if not self._in_container():
            return await self.wrapped.write_bytes(path, data)
        await self._call(WorkspaceCall(method='write_bytes', path=path, data=data))

    async def stat(self, path: str) -> FileEntry:
        if not self._in_container():
            return await self.wrapped.stat(path)
        return (await self._call(WorkspaceCall(method='stat', path=path))).entries[0]

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        if not self._in_container():
            return await self.wrapped.list_dir(path)
        return (await self._call(WorkspaceCall(method='list_dir', path=path))).entries

    async def make_dir(self, path: str) -> None:
        if not self._in_container():
            return await self.wrapped.make_dir(path)
        await self._call(WorkspaceCall(method='make_dir', path=path))

    async def remove(self, path: str) -> None:
        if not self._in_container():
            return await self.wrapped.remove(path)
        await self._call(WorkspaceCall(method='remove', path=path))

    async def move(self, src: str, dst: str) -> None:
        if not self._in_container():
            return await self.wrapped.move(src, dst)
        await self._call(WorkspaceCall(method='move', path=src, destination=dst))

    async def copy(self, src: str, dst: str) -> None:
        if not self._in_container():
            return await self.wrapped.copy(src, dst)
        await self._call(WorkspaceCall(method='copy', path=src, destination=dst))

    async def exists(self, path: str) -> bool:
        if not self._in_container():
            return await self.wrapped.exists(path)
        return (await self._call(WorkspaceCall(method='exists', path=path))).flag

    async def realpath(self, path: str) -> str:
        if not self._in_container():
            return await self.wrapped.realpath(path)
        return (await self._call(WorkspaceCall(method='realpath', path=path))).text

    async def _call(self, call: WorkspaceCall) -> WorkspaceCallResult:
        await self._ensure()
        return await self._dispatch(call, ref=self._ref)

    def _run_context(self) -> RunContext[Any]:
        """The ambient run context when it is this workspace's run, else the run's own context.

        The ambient context is the run's for the whole run (see `get_current_run_context`), and a tool call's
        own context while it is validated and executed, so hooks and tool bodies get the ambient branch. Outside
        the run (`result.workspace` after it) and in another run that uses this run's `result.workspace`, the
        run's own context serves, so the unit reaches this environment.
        """
        ambient = get_current_run_context()
        return ambient if ambient is not None and ambient.workspace is self else self._ctx

    async def _dispatch(
        self, call: WorkspaceCall, *, ref: WorkspaceRef | None, create_token: str | None = None
    ) -> WorkspaceCallResult:
        ctx = self._run_context()
        result = await self._durability._call_workspace(  # pyright: ignore[reportPrivateUsage]
            WorkspaceCallParams(run_context=ctx, ref=ref, call=call, create_token=create_token)
        )
        if result.error is not None:
            raise_error(result.error)
        return result

    @property
    def _is_ensured(self) -> bool:
        """Whether `ensure` has already completed for this run's workspace."""
        return self._working_dir is not None

    async def _ensure(self, ctx: RunContext[Any] | None = None) -> None:
        """Run `ensure` once for the run, under a lock so parallel first calls share one environment."""
        if self._working_dir is not None:
            return
        async with self._ensure_lock:
            if self._working_dir is not None:
                return
            current_container = self._durability._execution_container_id()  # pyright: ignore[reportPrivateUsage]
            if (
                not self._durability.ensure_workspace_on_start
                and self._owner_container_id is not None
                and current_container is not None
                and current_container != self._owner_container_id
            ):
                raise UserError(
                    'Cannot lazily ensure a parent run workspace from inside a concurrent unit when '
                    '`ensure_workspace_on_start=False`. Ensure the workspace in the parent workflow first or use '
                    '`ensure_workspace_on_start=True`.'
                )
            if ctx is not None:
                self._ctx = ctx
            ref = self.wrapped.ref
            # Only an `ensure` without a ref can create an environment, so only it draws a token.
            create_token: str | None = None
            if ref is None:
                durability = self._durability
                create_token = await durability._replay_stable_token(self._run_context())  # pyright: ignore[reportPrivateUsage]
            result = await self._dispatch(WorkspaceCall(method='ensure'), ref=ref, create_token=create_token)
            assert result.ref is not None
            if ref != result.ref:
                # A fresh environment: rebuild the selection on its ref, so a recovered run can reach it.
                # In-process engines created it on this very backend, so they only need the check.
                ctx = self._run_context()
                assert ctx.root_capability is not None
                rebuilt = select_workspace(ctx.root_capability, ctx, ref=result.ref)
                if rebuilt is None:
                    raise UserError(
                        f'No capability can supply workspace {result.ref.id!r} from provider '
                        f'{result.ref.provider!r}, which the run just created. A `get_workspace` hook that '
                        'creates an environment must also recognize its ref.'
                    )
                if self.wrapped.ref != result.ref:
                    self._backend = rebuilt
            self._ref = result.ref
            self._working_dir = result.text


class WorkspaceEnsurer(AbstractCapability[AgentDepsT]):
    """Runs `ensure` before the run body, from the `outermost` tier.

    The durability capability is `innermost`, so without this the first workspace call from another
    capability's `wrap_run` would run `ensure` itself through the lazy fallback.
    """

    _telemetry_internal = True

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        workspace = ctx.workspace
        if isinstance(workspace, DurableWorkspace):
            await workspace._ensure(ctx)  # pyright: ignore[reportPrivateUsage]
        return await handler()


class RejectWorkspaceInContainer(AbstractCapability[AgentDepsT]):
    """Refuse a workspace inside the container for the deprecated wrapper agents, which cannot make it durable.

    Added to every run inside the container, it also gives the run its engine's spec, so the run refuses a
    capability that can't run durably as it does under the durability capability.
    """

    _telemetry_internal = True

    def durable_traits(self) -> DurableTraits:
        return DurableTraits(safe_at_runtime=True)

    def __init__(self, *, spec: DurabilityEngineSpec, capability: str) -> None:
        self._spec = spec
        self._capability = capability

    def _durable_container_spec(self) -> DurabilityEngineSpec:
        return self._spec

    def _prepare_workspace(self, ctx: RunContext[AgentDepsT], workspace: Workspace, *, explicit: bool) -> Workspace:
        spec = self._spec
        raise UserError(
            f'Workspaces are not supported inside a {spec.engine_name} {spec.durable_container_noun} through the deprecated '
            f'wrapper agent. Use `Agent(..., capabilities=[{self._capability}()])`, which runs every workspace '
            f'operation as a durable unit, and attach the workspace through a capability such as `LocalWorkspace`.'
        )
