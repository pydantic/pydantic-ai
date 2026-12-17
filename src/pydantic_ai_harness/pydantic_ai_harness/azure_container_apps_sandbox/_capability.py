"""Capability that supplies an Azure Container Apps sandbox to an agent run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import innermost_backend, with_authority
from pydantic_ai_harness._workspace_provider import (
    check_env,
    check_integer,
    check_path_authority,
    check_provider,
    check_working_dir,
    reject_defer_loading,
)
from pydantic_ai_harness.azure_container_apps_sandbox._backend import (
    DEFAULT_AUTO_SUSPEND_SECONDS,
    DEFAULT_CPU,
    DEFAULT_MEMORY,
    PROVIDER,
    AutoSuspendMode,
    AzureContainerAppsSandboxBackend,
    destroy_sandbox,
)

if TYPE_CHECKING:
    from azure.containerapps.sandbox.aio import SandboxGroupClient

    from pydantic_ai.agent import AgentRunResult

_AUTO_SUSPEND_MODES = ('Memory', 'Disk')


class _SuppliedBackend(AzureContainerAppsSandboxBackend):
    """The backend `AzureContainerAppsSandbox` built for one run; the capability closes its client when that run ends."""

    def __init__(self, *, run_id: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.run_id = run_id
        # Until a run claims it, nothing closes this backend: a durable engine can build one per activity and drop
        # it, so its own client closes after each operation instead.
        self._close_after_operation = True

    def claim(self, owned: bool) -> None:
        """Keep the client open across operations while the run that closes it is in progress."""
        self._close_after_operation = not owned


@dataclass(kw_only=True)
class AzureContainerAppsSandbox(AbstractCapability[AgentDepsT]):
    """Supply an [Azure Container Apps sandbox](https://learn.microsoft.com/azure/container-apps/sandboxes-overview) as the run's workspace.

    A run with no reference creates a sandbox in your sandbox group on first use; pass a `WorkspaceRef` to attach to
    an existing one, which is resumed if it is suspended. Ending a run does not delete the sandbox: Azure suspends it
    after `auto_suspend_seconds` without use and keeps it until `destroy(ref)` deletes it.

    This capability supplies the workspace only. Compose it with capabilities that use it, such as `Coder`, `Shell`,
    and `FileSystem`. See [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/) for more.
    """

    client: SandboxGroupClient | None = None
    """A `SandboxGroupClient` (from `azure.containerapps.sandbox.aio`) for the sandbox group, to share across runs on
    one event loop; you close it. When `None`, each run opens one for the group `AZURE_SUBSCRIPTION_ID`,
    `AZURE_RESOURCE_GROUP` and `AZURE_CONTAINERAPPS_SANDBOX_GROUP` name, in the region
    `AZURE_CONTAINERAPPS_SANDBOX_REGION` (or at `AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT`), authenticated with
    `DefaultAzureCredential`, and closes it when the run ends. A spec cannot set it."""

    disk: str | None = None
    """Public image a new sandbox starts from; `'ubuntu'` when no source is given. An unknown image raises
    `WorkspaceUnavailableError` on first use."""

    disk_id: str | None = None
    """Private image a new sandbox starts from, instead of `disk`."""

    snapshot_id: str | None = None
    """Snapshot a new sandbox starts from, instead of `disk`."""

    cpu: str = DEFAULT_CPU
    """CPU of a new sandbox, in Kubernetes quantity form such as `'1000m'` (one core)."""

    memory: str = DEFAULT_MEMORY
    """Memory of a new sandbox, in Kubernetes quantity form such as `'2048Mi'`."""

    auto_suspend_seconds: int = DEFAULT_AUTO_SUSPEND_SECONDS
    """Seconds without use after which Azure suspends a new sandbox. An operation after a sandbox has been unused this
    long resumes it first, which takes a few seconds."""

    auto_suspend_mode: AutoSuspendMode = 'Memory'
    """What a suspended sandbox keeps: `'Memory'` keeps its disk and memory, so background processes carry on after
    it resumes; `'Disk'` keeps its disk only."""

    working_dir: str | None = None
    """Absolute directory commands start in and relative paths resolve against; `None` uses the sandbox's own.
    Created on a new sandbox; an attached sandbox must already have it."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also on an attached sandbox; a command's `env` is layered on top.
    Nothing is read from the host."""

    authority: Authority = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the sandbox's files: `'none'` for files nobody on the
    application's side wrote, such as a cloned third-party repository, and `'user'` for the user's own files.
    Anything below `'operator'` wraps the workspace in an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace]."""

    path_authority: Mapping[str, Authority] | None = None
    """Levels for some directories and files, overriding `authority` for the paths under them; the longest matching
    path wins. Paths are sandbox paths: relative ones resolve against the working directory, and `~` isn't expanded.
    See [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    def __post_init__(self) -> None:
        reject_defer_loading('AzureContainerAppsSandbox', self.defer_loading)
        # Checked here rather than at the first workspace operation, so a bad value fails where it is written.
        check_working_dir(self.working_dir)
        check_path_authority(self.path_authority)
        check_integer('auto_suspend_seconds', self.auto_suspend_seconds)
        if self.auto_suspend_mode not in _AUTO_SUSPEND_MODES:
            raise UserError(f"auto_suspend_mode must be 'Memory' or 'Disk', got {self.auto_suspend_mode!r}.")
        if sum(source is not None for source in (self.disk, self.disk_id, self.snapshot_id)) > 1:
            raise UserError(
                'Pass at most one of `disk`, `disk_id` and `snapshot_id`: a sandbox starts from one source.'
            )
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
        disk: str | None = None,
        disk_id: str | None = None,
        snapshot_id: str | None = None,
        cpu: str = DEFAULT_CPU,
        memory: str = DEFAULT_MEMORY,
        auto_suspend_seconds: int = DEFAULT_AUTO_SUSPEND_SECONDS,
        auto_suspend_mode: AutoSuspendMode = 'Memory',
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        authority: Authority = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
    ) -> AzureContainerAppsSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core falls back to the variadic base
        `from_spec`, because `client`'s `SandboxGroupClient` hint is a `TYPE_CHECKING` import, and publishes only the
        bare `'AzureContainerAppsSandbox'`.
        """
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            disk=disk,
            disk_id=disk_id,
            snapshot_id=snapshot_id,
            cpu=cpu,
            memory=memory,
            auto_suspend_seconds=auto_suspend_seconds,
            auto_suspend_mode=auto_suspend_mode,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
        )

    def backend(self, ref: WorkspaceRef) -> AzureContainerAppsSandboxBackend:
        """A lazy backend attached to an existing sandbox; close it with `aclose()` when `client` is `None`."""
        return AzureContainerAppsSandboxBackend(
            client=self.client,
            ref=ref,
            auto_suspend_seconds=self.auto_suspend_seconds,
            working_dir=self.working_dir,
            env=self.env,
        )

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Delete a sandbox by id without resuming it; one that is already gone returns quietly."""
        check_provider(ref, PROVIDER)
        await destroy_sandbox(self.client, ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` or `path_authority` asks for one."""
        return with_authority(self._run_backend(ctx, ref=ref), self.authority, self.path_authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it creates or attaches on first use."""
        if ref is not None and ref.provider != PROVIDER:
            return None
        return _SuppliedBackend(
            run_id=ctx.run_id,
            client=self.client,
            ref=ref,
            disk=self.disk,
            disk_id=self.disk_id,
            snapshot_id=self.snapshot_id,
            cpu=self.cpu,
            memory=self.memory,
            auto_suspend_seconds=self.auto_suspend_seconds,
            auto_suspend_mode=self.auto_suspend_mode,
            working_dir=self.working_dir,
            env=self.env,
        )

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        # Only the backend this run built: one passed in as `workspace=`, such as a parent run's handed to a
        # sub-agent, belongs to the run that built it and may still be in use.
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
