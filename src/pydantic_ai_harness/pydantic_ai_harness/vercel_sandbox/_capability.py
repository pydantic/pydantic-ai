"""Capability that supplies a Vercel Sandbox to an agent run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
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
from pydantic_ai_harness.vercel_sandbox._backend import (
    DEFAULT_EXECUTION_TIME_LIMIT,
    VercelSandboxBackend,
    destroy_sandbox,
)

if TYPE_CHECKING:
    from vercel.sandbox import SandboxClient

    from pydantic_ai.agent import AgentRunResult


class _SuppliedBackend(VercelSandboxBackend):
    """The backend `VercelSandbox` built for one run; the capability closes its client when that run ends."""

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
class VercelSandbox(AbstractCapability[AgentDepsT]):
    """Supply an isolated [Vercel Sandbox](https://vercel.com/docs/vercel-sandbox) as the run's workspace.

    A run with no reference creates a fresh sandbox on first use; pass a `WorkspaceRef` to attach to
    an existing one. Ending a run does not destroy the sandbox: Vercel stops its session at
    `execution_time_limit`, and a persistent sandbox is snapshotted then and resumed by the next run
    that attaches to it. Commands run under `sh -c` in the sandbox's working directory.

    This capability supplies the workspace only. Compose it with capabilities that use it, such as
    `Coder`, `Shell`, and `FileSystem`. See
    [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/) for more.
    """

    client: SandboxClient | None = None
    """A `vercel.sandbox.SandboxClient` to share across runs on one event loop; you close it. When `None`,
    each run opens one from the environment (`VERCEL_OIDC_TOKEN`, or `VERCEL_TOKEN` with `VERCEL_TEAM_ID`
    and `VERCEL_PROJECT_ID`) and closes it when the run ends."""

    image: str | None = None
    """Image a newly created sandbox boots from; Vercel's `vercel/sandbox/universal` when `None`. An unknown
    image raises `WorkspaceUnavailableError` on first use."""

    vcpus: int | None = None
    """vCPUs of a newly created sandbox, with 2 GB of memory each; Vercel's default (2) when `None`. Vercel
    accepts 1 or an even number up to your plan's limit."""

    persistent: bool = True
    """Whether a newly created sandbox is snapshotted when its session ends, so a later run resumes it with
    its files. When `False`, the sandbox is gone once its session ends."""

    execution_time_limit: int = DEFAULT_EXECUTION_TIME_LIMIT
    """Seconds a newly created sandbox's session runs before Vercel stops it, ending any command still
    running. The default, 45 minutes, is the most Vercel's Hobby plan allows; Pro and Enterprise plans
    allow up to 86400."""

    working_dir: str | None = None
    """Absolute directory commands start in and relative paths resolve against; `None` uses the sandbox's
    own (`/vercel/sandbox`). Created on a new sandbox; an attached sandbox must already have it."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also on an attached sandbox; a command's `env` is layered
    on top. Nothing is read from the host."""

    authority: Authority = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the sandbox's files: `'none'` for files nobody on the
    application's side wrote, such as a cloned third-party repository, and `'user'` for the user's own files.
    Anything below `'operator'` wraps the workspace in an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace]."""

    path_authority: Mapping[str, Authority] | None = None
    """Levels for some directories and files, overriding `authority` for the paths under them; the longest matching
    path wins. Paths are sandbox paths: relative ones resolve against the working directory, and `~` isn't expanded.
    See [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    def __post_init__(self) -> None:
        reject_defer_loading('VercelSandbox', self.defer_loading)
        # Checked here rather than at the first workspace operation, so a bad value fails where it is written.
        check_working_dir(self.working_dir)
        check_path_authority(self.path_authority)
        check_integer('vcpus', self.vcpus, optional=True)
        check_integer('execution_time_limit', self.execution_time_limit)
        check_env(self.env)

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
        image: str | None = None,
        vcpus: int | None = None,
        persistent: bool = True,
        execution_time_limit: int = DEFAULT_EXECUTION_TIME_LIMIT,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        authority: Authority = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
    ) -> VercelSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core falls back to the
        variadic base `from_spec`, because `client`'s `SandboxClient` hint is a `TYPE_CHECKING` import, and
        publishes only the bare `'VercelSandbox'`.
        """
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            image=image,
            vcpus=vcpus,
            persistent=persistent,
            execution_time_limit=execution_time_limit,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
        )

    def backend(self, ref: WorkspaceRef) -> VercelSandboxBackend:
        """Construct a lazy backend for an existing sandbox."""
        return VercelSandboxBackend(client=self.client, ref=ref, working_dir=self.working_dir, env=self.env)

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Destroy a sandbox by name, whatever state it is in, with the snapshots no other sandbox uses.

        A sandbox that no longer exists is already gone, so destroying it returns quietly.
        """
        check_provider(ref, 'vercel')
        await destroy_sandbox(self.client, ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` or `path_authority` asks for one."""
        return with_authority(self._run_backend(ctx, ref=ref), self.authority, self.path_authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it attaches or creates on first use."""
        if ref is not None and ref.provider != 'vercel':
            return None
        return _SuppliedBackend(
            run_id=ctx.run_id,
            client=self.client,
            ref=ref,
            image=self.image,
            vcpus=self.vcpus,
            persistent=self.persistent,
            execution_time_limit=self.execution_time_limit,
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
