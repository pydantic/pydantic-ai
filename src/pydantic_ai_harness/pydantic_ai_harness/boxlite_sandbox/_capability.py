"""Capability that supplies a local BoxLite micro-VM to an agent run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import authority_workspace
from pydantic_ai_harness._workspace_provider import (
    check_integer,
    check_working_dir,
    reject_defer_loading,
    require_asyncio,
    workspace_authority,
)
from pydantic_ai_harness.boxlite_sandbox import _backend
from pydantic_ai_harness.boxlite_sandbox._backend import BoxLiteSandboxBackend


@dataclass(kw_only=True)
class BoxLiteSandbox(AbstractCapability[AgentDepsT]):
    """Supply a [BoxLite](https://github.com/boxlite-ai/boxlite) micro-VM on this machine as the run's workspace.

    A run with no reference creates a fresh box on first use. Pass a `WorkspaceRef` supplied by the
    application to attach to a box from an earlier run; only ids in the form `BoxLiteSandbox` names its boxes are accepted.

    This capability supplies execution only. Compose it with tools or capabilities that use the
    workspace, such as `Coder`, `Shell`, or `FileSystem`.
    """

    image: str | None = None
    """OCI image a new box runs, such as `'python:3.12-slim'`; BoxLite's default, Alpine Linux, when `None`, unless
    `desktop` is set."""

    cpus: int | None = None
    """vCPUs for a new box; BoxLite's default when `None`."""

    memory_mb: int | None = None
    """Memory for a new box in MiB; BoxLite's default when `None`."""

    allow_internet_access: bool = False
    """Whether a new box gets outbound network access, made from this machine's network: the internet, but also its local network and services."""

    allowed_hosts: Sequence[str] | None = None
    """With `allow_internet_access`, the only hosts, IPs or CIDRs a new box can connect to, such as `['pypi.org', 'files.pythonhosted.org']`; `None` allows any."""

    working_dir: str | None = '/workspace'
    """Absolute directory commands start in and relative paths resolve against, created if missing; `None` uses the box's own."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also on an attached box; nothing is read from the host."""

    box_options: Mapping[str, Any] | None = field(default=None, repr=False)
    """Other keyword arguments for a new box's `boxlite.BoxOptions`, such as `volumes`, `ports`, `secrets` or `disk_size_gb`.

    The settings above own `image`, `cpus`, `memory_mib`, `network`, `working_dir`, `env` and `auto_delete` (and
    its deprecated `auto_remove`), so passing one of those here raises `UserError`.
    """

    desktop: bool | tuple[int, int] = False
    """Give the box a graphical display, for [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True` for
    1280x800, or its `(width, height)`. Without an `image`, a new box runs `debian:bookworm-slim`, and the first start
    installs the display programs, which needs `allow_internet_access`."""

    authority: Authority | Mapping[str, Authority] = 'operator'  # pyright: ignore[reportIncompatibleVariableOverride]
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
        reject_defer_loading('BoxLiteSandbox', self.defer_loading)
        check_integer('cpus', self.cpus, optional=True)
        check_integer('memory_mb', self.memory_mb, optional=True)
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('BoxLiteSandbox', self.authority, self.path_authority)
        self.path_authority = None
        try:
            # Built once here so a bad option fails when the agent is defined, not on its first run.
            self._new_backend(None)
        except (TypeError, ValueError) as error:
            raise UserError(str(error)) from error

    def backend(self, ref: WorkspaceRef) -> BoxLiteSandboxBackend:
        """Attach lazily to an existing box, one `BoxLiteSandbox` created."""
        _backend.check_ref(ref)
        return BoxLiteSandboxBackend(ref=ref, working_dir=self.working_dir, env=self.env, desktop=self.desktop)

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Delete a box by ref; one that is already gone returns quietly.

        It waits for a creation of the box still in progress in this process. Once the deletion has started,
        a cancelled caller waits for it to end.
        """
        _backend.check_ref(ref)
        require_asyncio(_backend.ASYNCIO_ONLY)
        await _backend.delete(ref.id)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        return authority_workspace(self._run_backend(ctx, ref=ref), self.authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it creates or attaches on first use."""
        del ctx
        if ref is not None:
            if ref.provider != 'boxlite':
                return None
            # A ref from message history only reaches boxes `BoxLiteSandbox` created.
            _backend.check_ref(ref)
        return self._new_backend(ref)

    def _new_backend(self, ref: WorkspaceRef | None) -> BoxLiteSandboxBackend:
        return BoxLiteSandboxBackend(
            ref=ref,
            image=self.image,
            cpus=self.cpus,
            memory_mb=self.memory_mb,
            allow_internet_access=self.allow_internet_access,
            allowed_hosts=self.allowed_hosts,
            working_dir=self.working_dir,
            env=self.env,
            box_options=self.box_options,
            desktop=self.desktop,
        )
