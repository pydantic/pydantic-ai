"""Capability that supplies a local Docker container to an agent run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._sandbox_lifecycle import SandboxState
from pydantic_ai_harness._workspace import authority_workspace
from pydantic_ai_harness._workspace_provider import (
    check_provider,
    check_working_dir,
    reject_defer_loading,
    workspace_authority,
)
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.docker_container._backend import (
    PROVIDER,
    DockerContainerBackend,
    container_status,
    remove_container,
    resolve_executable,
    start_container,
    stop_container,
)


@dataclass(kw_only=True)
class DockerContainer(AbstractCapability[AgentDepsT]):
    """Supply a local [Docker](https://www.docker.com/) container as the run's workspace, created on first use.

    ```python {test="skip"}
    from pydantic_ai import Agent
    from pydantic_ai_harness import Coder, DockerContainer

    agent = Agent('anthropic:claude-opus-5-5', capabilities=[DockerContainer(image='python:3.13-slim'), Coder()])
    ```

    A run with no reference creates a fresh container. Pass a `WorkspaceRef` supplied by the
    application to attach to a container created earlier. The container outlives the run: remove it
    with [`destroy`][pydantic_ai_harness.docker_container.DockerContainer.destroy].

    This capability supplies execution only. Compose it with tools or capabilities that use the
    workspace, such as `Coder`, `Shell`, or `FileSystem`.
    """

    image: str | None = None
    """The image for a new container, such as `'python:3.13-slim'`; it needs a POSIX `sh` and the usual file utilities.

    Without one, the capability only attaches to and removes containers by ref, and leaves a run without a ref
    to the agent's other workspace capabilities. With `desktop` set, it builds the desktop image instead.
    """

    working_dir: str | None = '/workspace'
    """Absolute directory in the container where commands start and relative paths resolve, created on first use if missing; `None` uses the image's own."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also in an attached container; nothing is read from the host."""

    allow_internet_access: bool = True
    """Whether a new container gets outbound network access, through Docker's default bridge: the internet, but also this machine's local network and services. `False` runs it with `--network none`."""

    docker_args: Sequence[str] = ()
    """Extra `docker run` arguments for a new container, such as `['--memory', '2g']` or a `--volume` mount.

    A new container gets `--pids-limit 2048` unless these pass their own.
    """

    executable: str = 'docker'
    """The container CLI to run; `'podman'` works too. It is looked up on `PATH` once, when the capability is created."""

    authority: Authority | Mapping[str, Authority] = 'operator'
    """The [authority][pydantic_ai.messages.Authority] of the container's files: `'none'` for files nobody on the
    application's side wrote, such as a cloned third-party repository, and `'user'` for the user's own files.
    Anything below `'operator'` wraps the workspace in an [`AuthorityWorkspace`][pydantic_ai.workspaces.AuthorityWorkspace].

    It can also map paths to levels, such as `{'vendor': 'none'}`: `'.'` is the working directory (`'operator'`
    when left out), and the most specific path wins, so a file beats its directory. Paths are container paths: relative
    ones resolve against the working directory, and `~` isn't expanded. See
    [`Workspace.authority_of`][pydantic_ai.workspaces.Workspace.authority_of]."""

    path_authority: Mapping[str, Authority] | None = None
    """Deprecated: put these paths in the `authority` mapping instead."""

    desktop: bool | tuple[int, int] = False
    """Give the container a graphical display, for [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True`
    for 1280x800, or its `(width, height)`."""

    _executable_path: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        reject_defer_loading('DockerContainer', self.defer_loading)
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('DockerContainer', self.authority, self.path_authority)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.path_authority = None
        checked_desktop_size(self.desktop)
        self._executable_path = resolve_executable(self.executable)

    def backend(self, ref: WorkspaceRef | None = None) -> DockerContainerBackend:
        """Build a lazy backend for an existing container (`ref`) or a fresh one (`ref=None`).

        Raises `UserError` when `ref` is `None` and neither `image` nor `desktop` is configured.
        """
        if ref is not None:
            return DockerContainerBackend(
                ref=ref,
                working_dir=self.working_dir,
                env=self.env,
                executable=self._executable_path,
                desktop=self.desktop,
            )
        if self.image is None and not self.desktop:
            raise UserError('`DockerContainer` needs `image` or `desktop=True` to create a new container.')
        return DockerContainerBackend(
            image=self.image,
            working_dir=self.working_dir,
            env=self.env,
            allow_internet_access=self.allow_internet_access,
            docker_args=self.docker_args,
            executable=self._executable_path,
            desktop=self.desktop,
        )

    async def status(self, ref: WorkspaceRef) -> SandboxState:
        """Read the live state of a container this capability created without starting it."""
        check_provider(ref, PROVIDER)
        return await container_status(ref.id, executable=self._executable_path)

    async def sleep(self, ref: WorkspaceRef) -> None:
        """Stop a container this capability created, preserving its filesystem."""
        check_provider(ref, PROVIDER)
        await stop_container(ref.id, executable=self._executable_path)

    async def wake(self, ref: WorkspaceRef) -> None:
        """Start a stopped container this capability created."""
        check_provider(ref, PROVIDER)
        await start_container(ref.id, executable=self._executable_path)

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Remove a container and its anonymous volumes, whether it is running or not."""
        check_provider(ref, PROVIDER)
        await remove_container(ref.id, executable=self._executable_path)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        return authority_workspace(self._run_backend(ctx, ref=ref), self.authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it creates or attaches on first use."""
        del ctx
        if ref is not None:
            return self.backend(ref) if ref.provider == PROVIDER else None
        if self.image is None and not self.desktop:
            return None
        return self.backend(None)
