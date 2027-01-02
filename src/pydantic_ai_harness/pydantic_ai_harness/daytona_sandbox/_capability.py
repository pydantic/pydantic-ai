"""Capability that supplies a Daytona sandbox to an agent run."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._sandbox_lifecycle import SandboxState
from pydantic_ai_harness._workspace import authority_workspace, innermost_backend
from pydantic_ai_harness._workspace_provider import (
    check_integer,
    check_provider,
    check_working_dir,
    reject_defer_loading,
    workspace_authority,
)
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.daytona_sandbox._backend import (
    DaytonaSandboxBackend,
    destroy_sandbox,
    sandbox_status,
    secrets_error,
    sleep_sandbox,
)

if TYPE_CHECKING:
    from daytona import AsyncDaytona

    from pydantic_ai.agent import AgentRunResult


class _SuppliedBackend(DaytonaSandboxBackend):
    """The backend `DaytonaSandbox` built for one run; the capability closes its client when that run ends."""

    def __init__(self, *, run_id: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.run_id = run_id
        # Until a run claims it, nothing closes this backend: Temporal builds one per activity and
        # drops it, so its own client closes after each operation instead.
        self._close_after_operation = True

    def claim(self, owned: bool) -> None:
        """Keep the client open across operations while the run that closes it is in progress."""
        self._close_after_operation = not owned


@dataclass(kw_only=True)
class DaytonaSandbox(AbstractCapability[AgentDepsT]):
    """Supply an isolated [Daytona](https://www.daytona.io) sandbox as the run's workspace.

    A run with no reference creates a fresh sandbox on first use; pass a `WorkspaceRef` to attach
    to an existing one. Ending a run does not delete the sandbox: Daytona stops it when idle and
    keeps it until you delete it. Commands run under `sh -c` as the sandbox's default user.

    This capability supplies the workspace only. Compose it with capabilities that use it, such
    as `Coder`, `Shell`, and `FileSystem`. See
    [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/) for more.
    """

    client: AsyncDaytona | None = None
    """A `daytona.AsyncDaytona` to share across runs on one event loop; you close it. When `None`,
    each run opens one from `DAYTONA_API_KEY` and closes it when the run ends."""

    snapshot: str | None = None
    """Daytona snapshot a newly created sandbox starts from; Daytona's default when `None`.
    An unknown snapshot raises `WorkspaceUnavailableError` on first use."""

    idle_timeout: int | None = None
    """Idle seconds before Daytona stops a newly created sandbox, a whole number of minutes; `0` disables it, and
    `None` keeps Daytona's default (15 minutes for a container; a VM pauses after 60 instead). Attaching
    starts a stopped or paused sandbox again."""

    allow_internet_access: bool = True
    """Whether a newly created sandbox may reach the internet. When `False`, Daytona's Tier 3 and 4
    block everything; lower tiers keep package registries, GitHub, and AI APIs reachable."""

    working_dir: str | None = None
    """Absolute directory commands start in and relative paths resolve against; `None` uses the sandbox's own.
    Created on a new sandbox; an attached sandbox must already have it."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also on an attached sandbox; a command's `env` is
    layered on top. Nothing is read from the host."""

    authority: Authority | Mapping[str, Authority] = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the sandbox's files: `'none'` for files nobody on the
    application's side wrote, such as a cloned third-party repository, and `'user'` for the user's own files.
    Anything below `'operator'` wraps the workspace in an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace].

    It can also map paths to levels, such as `{'vendor': 'none'}`: `'.'` is the working directory (`'operator'`
    when left out), and the most specific path wins, so a file beats its directory. Paths are sandbox paths: relative
    ones resolve against the working directory, and `~` isn't expanded. See
    [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    path_authority: Mapping[str, Authority] | None = None
    """Deprecated: put these paths in the `authority` mapping instead."""
    secrets: Mapping[str, str] | None = None
    """Daytona's `secrets` for a new sandbox, passed to `AsyncDaytona.create` unchanged: environment
    variable name to Secret name. The variable holds a placeholder, and Daytona swaps in the real value
    in HTTPS request headers as requests leave for the Secret's `hosts` (any host if it has none). An
    attached sandbox keeps the ones it was created with."""

    desktop: bool | tuple[int, int] = False
    """Give the sandbox a graphical display, for [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True`
    for 1280x800, or its `(width, height)`. The size applies to a new sandbox. A sandbox the run attaches to keeps its
    own size."""

    def __post_init__(self) -> None:
        reject_defer_loading('DaytonaSandbox', self.defer_loading)
        # Checked here rather than at the first workspace operation, so a bad value fails where it is written.
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('DaytonaSandbox', self.authority, self.path_authority)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.path_authority = None
        check_integer('idle_timeout', self.idle_timeout, minimum=0, optional=True)
        if self.idle_timeout is not None and self.idle_timeout % 60:
            raise UserError('Daytona stops idle sandboxes in whole minutes: pass `idle_timeout` as a multiple of 60.')
        checked_desktop_size(self.desktop)
        if (error := secrets_error(self.secrets, self.env)) is not None:
            raise UserError(f'{error}.')

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
        snapshot: str | None = None,
        idle_timeout: int | None = None,
        allow_internet_access: bool = True,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
        secrets: Mapping[str, str] | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> DaytonaSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core falls back to the
        variadic base `from_spec`, because `client`'s `AsyncDaytona` hint is a `TYPE_CHECKING` import, and
        publishes only the bare `'DaytonaSandbox'`.
        """
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            snapshot=snapshot,
            idle_timeout=idle_timeout,
            allow_internet_access=allow_internet_access,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
            secrets=secrets,
            desktop=desktop,
        )

    def backend(self, ref: WorkspaceRef | None = None) -> DaytonaSandboxBackend:
        """Build a lazy backend for an existing sandbox (`ref`) or a fresh one (`ref=None`).

        Pass a caller-managed `client=` when sharing this capability across provider-neutral code;
        when `self.client` is `None`, close the returned backend with `await backend.aclose()`.
        """
        return DaytonaSandboxBackend(
            client=self.client,
            ref=ref,
            snapshot=self.snapshot,
            auto_stop_interval=None if self.idle_timeout is None else self.idle_timeout // 60,
            allow_internet_access=self.allow_internet_access,
            working_dir=self.working_dir,
            env=self.env,
            secrets=self.secrets,
            desktop=self.desktop,
        )

    async def status(self, ref: WorkspaceRef) -> SandboxState:
        """Read the sandbox's live state without waking or starting it."""
        check_provider(ref, 'daytona')
        return await sandbox_status(self.client, ref.id)

    async def sleep(self, ref: WorkspaceRef) -> None:
        """Stop a sandbox by ID without starting it first."""
        check_provider(ref, 'daytona')
        await sleep_sandbox(self.client, ref.id)

    async def wake(self, ref: WorkspaceRef) -> None:
        """Start a stopped or archived sandbox by ID without running a command."""
        check_provider(ref, 'daytona')
        async with aclosing(self.backend(ref)) as backend:
            await backend.get_sandbox()

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Delete a sandbox by ID without starting it, including one Daytona has stopped.

        A sandbox that no longer exists is already gone, so destroying it returns quietly.
        """
        check_provider(ref, 'daytona')
        await destroy_sandbox(self.client, ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        return authority_workspace(self._run_backend(ctx, ref=ref), self.authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it attaches or creates on first use."""
        if ref is not None and ref.provider != 'daytona':
            return None
        return _SuppliedBackend(
            run_id=ctx.run_id,
            client=self.client,
            ref=ref,
            snapshot=self.snapshot,
            auto_stop_interval=None if self.idle_timeout is None else self.idle_timeout // 60,
            allow_internet_access=self.allow_internet_access,
            working_dir=self.working_dir,
            env=self.env,
            secrets=self.secrets,
            desktop=self.desktop,
        )

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        # Only the backend this run built: one passed in as `workspace=`, such as a parent run's
        # handed to a sub-agent, belongs to the run that built it and may still be in use.
        backend = innermost_backend(ctx.workspace)
        owned = backend if isinstance(backend, _SuppliedBackend) and backend.run_id == ctx.run_id else None
        if owned is not None:
            owned.claim(True)
        try:
            return await handler()
        finally:
            if owned is not None:
                # `result.workspace` outlives the run, with no one left to close it.
                owned.claim(False)
                await owned.aclose()
