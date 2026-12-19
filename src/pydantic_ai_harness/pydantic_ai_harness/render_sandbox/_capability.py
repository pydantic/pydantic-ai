"""Capability that supplies a Render sandbox to an agent run."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from render import RenderAsync

from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import innermost_backend, with_authority
from pydantic_ai_harness._workspace_provider import (
    check_path_authority,
    check_provider,
    check_working_dir,
    reject_defer_loading,
)
from pydantic_ai_harness.computer_use._display import checked_desktop_size

from ._backend import (
    DEFAULT_SANDBOX_TIMEOUT,
    RenderSandboxBackend,
    check_sandbox_timeout,
    terminate_sandbox,
)

if TYPE_CHECKING:
    from pydantic_ai.agent import AgentRunResult


class _SuppliedBackend(RenderSandboxBackend):
    """The backend `RenderSandbox` built for one run; it keeps one client open until that run ends."""

    def __init__(self, *, run_id: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.run_id = run_id
        # Until a run claims it, nothing closes this backend: Temporal builds one per activity and
        # drops it, so its own client closes after each operation instead.
        self._close_after_operation = True

    def claim(self, owned: bool) -> None:
        """Keep the client open across operations while the run that closes it is in progress."""
        self._close_after_operation = not owned

    async def aclose(self) -> None:
        """Close the client once no operation is using it."""
        await self._close_if_idle()


@dataclass(kw_only=True)
class RenderSandbox(AbstractCapability[AgentDepsT]):
    """Supply an isolated [Render sandbox](https://render.com/docs/sandboxes) as the run's workspace.

    A run with no reference creates a fresh sandbox on first use. Pass a `WorkspaceRef` supplied by the
    application to attach to an environment managed elsewhere. Ending a run does not terminate the
    sandbox: store `result.workspace.ref` and call `destroy(ref)`, or let `sandbox_timeout` end it.

    This capability supplies execution only. Compose it with tools or capabilities that use the
    workspace, such as `Coder`, `Shell`, or `FileSystem`.
    """

    client: RenderAsync | None = None
    """A caller-owned `render.RenderAsync`, never closed for you.

    When omitted, each run opens one from `RENDER_API_KEY` and `RENDER_WORKSPACE_ID` and closes it when the run ends.
    """

    allow_internet_access: bool = True
    """Whether a newly created sandbox may reach the internet; without it, commands such as `pip install` fail."""

    sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT
    """Seconds a newly created sandbox lives before Render terminates it, up to 86400."""

    working_dir: str | None = None
    """Absolute directory commands start in and relative paths resolve against.

    Created on a new sandbox; an attached sandbox must already have it. `None` uses the sandbox's home directory.
    """

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also on an attached sandbox; nothing is read from the host."""

    authority: Authority = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the sandbox's files: `'none'` for files nobody on the
    application's side wrote, such as a cloned third-party repository, and `'user'` for the user's own files.
    Anything below `'operator'` wraps the workspace in an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace]."""

    path_authority: Mapping[str, Authority] | None = None
    """Levels for some directories and files, overriding `authority` for the paths under them; the longest matching
    path wins. Paths are sandbox paths: relative ones resolve against the working directory, and `~` isn't expanded.
    See [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    desktop: bool | tuple[int, int] = False
    """Give the sandbox a graphical display, for [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True`
    for 1280x800, or its `(width, height)`. The first use installs the desktop's programs with `apt-get`, so creating
    a new sandbox without `allow_internet_access` raises `UserError`; attaching to one doesn't."""

    def __post_init__(self) -> None:
        reject_defer_loading('RenderSandbox', self.defer_loading)
        check_sandbox_timeout(self.sandbox_timeout)
        check_working_dir(self.working_dir)
        check_path_authority(self.path_authority)
        checked_desktop_size(self.desktop)

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
        allow_internet_access: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        authority: Authority = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> RenderSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core reads `__init__`, and
        `client`'s `RenderAsync` hint has no JSON schema, so only the bare `'RenderSandbox'` is published.
        """
        return cls(
            id=id,
            description=description,
            defer_loading=defer_loading,
            allow_internet_access=allow_internet_access,
            sandbox_timeout=sandbox_timeout,
            working_dir=working_dir,
            env=env,
            authority=authority,
            path_authority=path_authority,
            desktop=desktop,
        )

    def backend(self, ref: WorkspaceRef) -> RenderSandboxBackend:
        """Attach lazily to an existing Render sandbox."""
        return RenderSandboxBackend(
            client=self.client, ref=ref, working_dir=self.working_dir, env=self.env, desktop=self.desktop
        )

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Terminate the sandbox identified by `ref`; an already terminated or unknown one returns quietly.

        Rejected credentials raise `WorkspaceUnavailableError`.
        """
        check_provider(ref, 'render')
        await terminate_sandbox(self.client, ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` or `path_authority` asks for one."""
        return with_authority(self._run_backend(ctx, ref=ref), self.authority, self.path_authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Supply a new sandbox workspace or attach to a recognized Render reference."""
        if ref is not None and ref.provider != 'render':
            return None
        return _SuppliedBackend(
            run_id=ctx.run_id,
            client=self.client,
            ref=ref,
            allow_internet_access=self.allow_internet_access,
            sandbox_timeout=self.sandbox_timeout,
            working_dir=self.working_dir,
            env=self.env,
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
