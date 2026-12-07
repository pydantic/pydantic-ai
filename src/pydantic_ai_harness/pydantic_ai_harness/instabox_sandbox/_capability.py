"""Capability that supplies an InstaBox cloud sandbox to an agent run."""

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
from pydantic_ai_harness.instabox_sandbox._backend import InstaboxSandboxBackend, destroy_machine

if TYPE_CHECKING:
    from instabox import Client

    from pydantic_ai.agent import AgentRunResult


class _SuppliedBackend(InstaboxSandboxBackend):
    """The backend `InstaboxSandbox` built for one run; the capability closes its client when that run ends."""

    def __init__(self, *, run_id: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.run_id = run_id
        # Until a run claims it, nothing closes this backend: durable workers build one per
        # activity and drop it, so its own client closes after each operation instead.
        self._close_after_operation = True

    def claim(self, owned: bool) -> None:
        """Keep the client open across operations while the run that closes it is in progress."""
        self._close_after_operation = not owned


@dataclass(kw_only=True)
class InstaboxSandbox(AbstractCapability[AgentDepsT]):
    """Supply an isolated [InstaBox](https://instabox.sh) cloud sandbox as the run's workspace.

    A run with no reference creates a fresh sandbox on first use; pass a `WorkspaceRef` to attach
    to an existing one. Ending a run does not delete the sandbox: InstaBox pauses idle sandboxes
    according to `auto_suspend_after_seconds` (or your plan default) and keeps their `/data` disk
    until you delete them or `delete_after_seconds` elapses.

    This capability supplies the workspace only. Compose it with capabilities that use it, such
    as `Coder`, `Shell`, and `FileSystem`. See
    [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/) for more.
    """

    client: Client | None = None
    """An `instabox.Client` to share across runs; you close it. When `None`, each run opens one
    from `INSTABOX_API_KEY` (and optional `INSTABOX_API_URL`) and closes it when the run ends."""

    template: str | None = None
    """InstaBox template ID for a newly created sandbox (for example `'agent-browser'` or
    `'id@version'`); SDK default when `None`. Cannot be combined with `snapshot_id`."""

    snapshot_id: str | None = None
    """InstaBox snapshot ID a newly created sandbox starts from. Cannot be combined with `template`."""

    vcpus: int | None = None
    """Number of vCPUs for a newly created sandbox; template default when `None`."""

    mem_mib: int | None = None
    """Memory in MiB for a newly created sandbox; template default when `None`."""

    persistent_disk_gib: int | None = None
    """Persistent `/data` disk size in GiB for a newly created sandbox; template default when `None`."""

    org_id: str | None = None
    """InstaBox organization ID for a newly created sandbox; API key's default when `None`."""

    metadata: Mapping[str, str] | None = None
    """Key-value metadata tags attached to a newly created sandbox."""

    auto_suspend_after_seconds: int | None = None
    """Idle seconds before InstaBox pauses a newly created sandbox; `0` disables it where allowed,
    and `None` keeps the plan default. Commands automatically resume a paused sandbox."""

    delete_after_seconds: int | None = None
    """Seconds from creation until InstaBox automatically deletes a newly created sandbox; `None`
    keeps it until you call `destroy(ref)`."""

    gpu: str | None = None
    """GPU request for a newly created sandbox, such as `'l4'` or `'h100:2'`."""

    working_dir: str | None = None
    """Absolute directory commands start in and relative paths resolve against; `None` uses the
    sandbox's own (`/data/home`). Created on a new sandbox; an attached sandbox must already have it."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also on an attached sandbox; a command's `env` is
    layered on top. Nothing is read from the host."""

    authority: Authority = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the sandbox's files: `'none'` for files
    nobody on the application's side wrote, such as a cloned third-party repository, and `'user'`
    for the user's own files. Anything below `'operator'` wraps the workspace in an
    [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace]."""

    path_authority: Mapping[str, Authority] | None = None
    """Levels for some directories and files, overriding `authority` for the paths under them; the
    longest matching path wins. Paths are sandbox paths: relative ones resolve against the working
    directory, and `~` isn't expanded. See [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    def __post_init__(self) -> None:
        reject_defer_loading('InstaboxSandbox', self.defer_loading)
        check_working_dir(self.working_dir)
        check_path_authority(self.path_authority)
        check_integer('vcpus', self.vcpus, minimum=1, optional=True)
        check_integer('mem_mib', self.mem_mib, minimum=1, optional=True)
        check_integer('persistent_disk_gib', self.persistent_disk_gib, minimum=1, optional=True)
        check_integer('auto_suspend_after_seconds', self.auto_suspend_after_seconds, minimum=0, optional=True)
        check_integer('delete_after_seconds', self.delete_after_seconds, minimum=1, optional=True)
        if self.template is not None and self.snapshot_id is not None:
            raise UserError('pass either `template` or `snapshot_id`, not both.')
        if self.metadata is not None and (
            not isinstance(self.metadata, Mapping)
            or any(type(key) is not str or type(value) is not str for key, value in self.metadata.items())
        ):
            raise TypeError('metadata keys and values must be strings')
        check_env(self.env)

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
        template: str | None = None,
        snapshot_id: str | None = None,
        vcpus: int | None = None,
        mem_mib: int | None = None,
        persistent_disk_gib: int | None = None,
        org_id: str | None = None,
        metadata: Mapping[str, str] | None = None,
        auto_suspend_after_seconds: int | None = None,
        delete_after_seconds: int | None = None,
        gpu: str | None = None,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        authority: Authority = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
    ) -> InstaboxSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Omitting `client` keeps the
        `TYPE_CHECKING` SDK import out of the spec schema while publishing every serializable option.
        """
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            template=template,
            snapshot_id=snapshot_id,
            vcpus=vcpus,
            mem_mib=mem_mib,
            persistent_disk_gib=persistent_disk_gib,
            org_id=org_id,
            metadata=metadata,
            auto_suspend_after_seconds=auto_suspend_after_seconds,
            delete_after_seconds=delete_after_seconds,
            gpu=gpu,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
        )

    def backend(self, ref: WorkspaceRef) -> InstaboxSandboxBackend:
        """Construct a lazy backend for an existing InstaBox sandbox."""
        return InstaboxSandboxBackend(
            client=self.client,
            ref=ref,
            working_dir=self.working_dir,
            env=self.env,
        )

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Delete an InstaBox sandbox by canonical machine id (`m_...`), whatever state it is in.

        A sandbox that no longer exists is already gone, so destroying it returns quietly. Passing
        a mutable sandbox name rather than a canonical machine id raises `ValueError`.
        """
        check_provider(ref, 'instabox')
        await destroy_machine(self.client, ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` or `path_authority` asks for one."""
        return with_authority(self._run_backend(ctx, ref=ref), self.authority, self.path_authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it attaches or creates on first use."""
        if ref is not None and ref.provider != 'instabox':
            return None
        return _SuppliedBackend(
            run_id=ctx.run_id,
            client=self.client,
            ref=ref,
            template=self.template,
            snapshot_id=self.snapshot_id,
            vcpus=self.vcpus,
            mem_mib=self.mem_mib,
            persistent_disk_gib=self.persistent_disk_gib,
            org_id=self.org_id,
            metadata=self.metadata,
            auto_suspend_after_seconds=self.auto_suspend_after_seconds,
            delete_after_seconds=self.delete_after_seconds,
            gpu=self.gpu,
            working_dir=self.working_dir,
            env=self.env,
        )

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        backend = innermost_backend(ctx.workspace)
        owned = backend if isinstance(backend, _SuppliedBackend) and backend.run_id == ctx.run_id else None
        if owned is not None:
            owned.claim(True)
        try:
            return await handler()
        finally:
            if owned is not None:
                owned.claim(False)
                await owned.aclose()
