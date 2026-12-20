"""Capability that supplies a Platinum sandbox to an agent run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import authority_workspace, innermost_backend
from pydantic_ai_harness._workspace_provider import (
    check_env,
    check_integer,
    check_working_dir,
    reject_defer_loading,
    workspace_authority,
)
from pydantic_ai_harness.platinum_sandbox._backend import (
    DEFAULT_WORKING_DIR,
    PlatinumSandboxBackend,
    check_ref,
    destroy_sandbox,
)

if TYPE_CHECKING:
    from platinum.aio import AsyncPlatinum

    from pydantic_ai.agent import AgentRunResult


class _SuppliedBackend(PlatinumSandboxBackend):
    """The backend `PlatinumSandbox` built for one run; the capability closes its client when that run ends."""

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
class PlatinumSandbox(AbstractCapability[AgentDepsT]):
    """Supply an isolated [Platinum](https://www.platinum.dev) sandbox, a Cloud Hypervisor microVM, as the run's workspace.

    A run with no reference creates a fresh sandbox on first use; pass a `WorkspaceRef` to attach to an existing
    one, which is started if it is stopped. Ending a run does not delete the sandbox: it keeps running, and
    billing, until you delete it or `idle_timeout` stops it. Commands run under `sh -c` as the template's
    user, `root` on Platinum's default template.

    This capability supplies the workspace only. Compose it with capabilities that use it, such
    as `Coder`, `Shell`, and `FileSystem`. See
    [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/) for more.
    """

    client: AsyncPlatinum | None = None
    """A `platinum.AsyncPlatinum` to share across runs on one event loop; you close it. When `None`,
    each run opens one from `PT_TOKEN` and `PT_API_URL` and closes it when the run ends."""

    template: str | None = None
    """Platinum template a newly created sandbox boots from; Platinum's default, `pt-base`, when `None`.
    An unknown template raises `WorkspaceUnavailableError` on first use."""

    cpu: int | None = None
    """vCPUs of a newly created sandbox; the template's default when `None`."""

    ram_mb: int | None = None
    """Memory of a newly created sandbox, in MiB; the template's default when `None`."""

    disk_gb: int | None = None
    """Disk of a newly created sandbox, in GB; the template's default when `None`."""

    idle_timeout: int | None = None
    """Idle seconds before Platinum stops a newly created sandbox, a whole number of minutes; `0` disables it, and
    `None` keeps Platinum's default, which never stops it. A stopped sandbox keeps its memory and disk, and the next
    operation starts it again."""

    allow_internet_access: bool = True
    """Whether a newly created sandbox may reach the internet. `False` applies a deny-all egress policy
    before the sandbox boots; the hosts of its `secrets` stay reachable."""

    secrets: Sequence[str] | None = None
    """Names of organization secrets a newly created sandbox may spend. Platinum's egress proxy writes each one
    into the request headers of its allowed hosts, so the agent's commands use the key without holding it. An
    attached sandbox keeps the ones it was created with."""

    working_dir: str | None = DEFAULT_WORKING_DIR
    """Absolute directory commands start in and relative paths resolve against, created if it is missing, also
    on an attached sandbox. `None` keeps the template's own, `/` on `pt-base`."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also on an attached sandbox; a command's `env` is
    layered on top. A newly created sandbox also keeps them in its own environment. Nothing is read from the host."""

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

    def __post_init__(self) -> None:
        reject_defer_loading('PlatinumSandbox', self.defer_loading)
        # Checked here rather than at the first workspace operation, so a bad value fails where it is written.
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('PlatinumSandbox', self.authority, self.path_authority)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.path_authority = None
        for name, value in (('cpu', self.cpu), ('ram_mb', self.ram_mb), ('disk_gb', self.disk_gb)):
            check_integer(name, value, optional=True)
        check_integer('idle_timeout', self.idle_timeout, minimum=0, optional=True)
        if self.idle_timeout is not None and self.idle_timeout % 60:
            raise UserError('Platinum stops idle sandboxes in whole minutes: pass `idle_timeout` as a multiple of 60.')
        if isinstance(self.secrets, str):
            raise UserError(f'`secrets` takes a list of secret names, such as [{self.secrets!r}], not a string.')
        try:
            check_env(self.env)
        except (TypeError, ValueError) as error:
            raise UserError(f'`env`: {error}.') from None

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
        template: str | None = None,
        cpu: int | None = None,
        ram_mb: int | None = None,
        disk_gb: int | None = None,
        idle_timeout: int | None = None,
        allow_internet_access: bool = True,
        secrets: Sequence[str] | None = None,
        working_dir: str | None = DEFAULT_WORKING_DIR,
        env: Mapping[str, str] | None = None,
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
    ) -> PlatinumSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core falls back to the
        variadic base `from_spec`, because `client`'s `AsyncPlatinum` hint is a `TYPE_CHECKING` import, and
        publishes only the bare `'PlatinumSandbox'`.
        """
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            template=template,
            cpu=cpu,
            ram_mb=ram_mb,
            disk_gb=disk_gb,
            idle_timeout=idle_timeout,
            allow_internet_access=allow_internet_access,
            secrets=secrets,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
        )

    def backend(self, ref: WorkspaceRef) -> PlatinumSandboxBackend:
        """Construct a lazy backend for an existing sandbox."""
        return PlatinumSandboxBackend(client=self.client, ref=ref, working_dir=self.working_dir, env=self.env)

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Delete a sandbox by id without starting it, whatever state it is in.

        A sandbox that no longer exists is already gone, so destroying it returns quietly.
        """
        check_ref(ref)
        await destroy_sandbox(self.client, ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        return authority_workspace(self._run_backend(ctx, ref=ref), self.authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it attaches or creates on first use."""
        if ref is not None and ref.provider != 'platinum':
            return None
        return _SuppliedBackend(
            run_id=ctx.run_id,
            client=self.client,
            ref=ref,
            template=self.template,
            cpu=self.cpu,
            ram_mb=self.ram_mb,
            disk_gb=self.disk_gb,
            auto_stop_minutes=None if self.idle_timeout is None else self.idle_timeout // 60,
            allow_internet_access=self.allow_internet_access,
            secrets=self.secrets,
            working_dir=self.working_dir,
            env=self.env,
        )

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        # Only the backend this run built: one passed in as `workspace=`, such as a parent run's
        # handed to a subagent, belongs to the run that built it and may still be in use.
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
