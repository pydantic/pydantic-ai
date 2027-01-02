"""Capability that supplies a local Docker container to an agent run."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any

from pydantic import StringConstraints, TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import authority_workspace
from pydantic_ai_harness._workspace_provider import (
    check_provider,
    check_working_dir,
    claim_for_destroy,
    reject_defer_loading,
    resource_scope,
    workspace_authority,
)
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.docker_container._backend import (
    PROVIDER,
    DockerContainerBackend,
    remove_container,
    resolve_executable,
    verify_daemon_id,
)
from pydantic_ai_harness.resource_ledger import (
    HoldsResources,
    ReleaseOutcome,
    ResourceEntry,
    ResourceLedger,
    ResourceOwner,
)

_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


class _DockerLedgerData(TypedDict):
    name: _NonEmptyStr
    daemon_id: _NonEmptyStr


_docker_ledger_data_adapter = TypeAdapter(_DockerLedgerData)


@dataclass(kw_only=True)
class DockerContainer(AbstractCapability[AgentDepsT], HoldsResources):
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

    ledger: ResourceLedger | Callable[[RunContext[AgentDepsT]], ResourceLedger | None] | None = field(
        default=None, repr=False, compare=False
    )
    """Optional [`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger] (or per-run factory) to record
    containers before creation and attach them once started, for crash-safe cleanup via [`release`][pydantic_ai_harness.docker_container.DockerContainer.release].
    A spec cannot set it."""

    resource_owner: Callable[[RunContext[AgentDepsT]], ResourceOwner] | None = field(
        default=None, repr=False, compare=False
    )
    """Optional per-run factory for the [`ResourceOwner`][pydantic_ai_harness.resource_ledger.ResourceOwner] recorded in
    `ledger`; defaults to `ResourceOwner('conversation', ctx.conversation_id)`. Requires `ledger` to be set.
    A spec cannot set it."""

    _executable_path: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        reject_defer_loading('DockerContainer', self.defer_loading)
        if self.resource_owner is not None and self.ledger is None:
            raise UserError('`resource_owner` requires `ledger` to be set.')
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('DockerContainer', self.authority, self.path_authority)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.path_authority = None
        checked_desktop_size(self.desktop)
        self._executable_path = resolve_executable(self.executable)

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        image: str | None = None,
        working_dir: str | None = '/workspace',
        env: Mapping[str, str] | None = None,
        allow_internet_access: bool = True,
        docker_args: Sequence[str] = (),
        executable: str = 'docker',
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
        desktop: bool | tuple[int, int] = False,
        **kwargs: Any,
    ) -> DockerContainer[Any]:
        """Build from an agent spec, naming the fields a spec can express."""
        for unsupported in ('ledger', 'resource_owner'):
            if unsupported in kwargs:
                raise UserError(f'`DockerContainer` spec cannot set `{unsupported}`.')
        return cls(
            id=id,
            description=description,
            image=image,
            working_dir=working_dir,
            env=env,
            allow_internet_access=allow_internet_access,
            docker_args=docker_args,
            executable=executable,
            authority=authority,
            path_authority=path_authority,
            desktop=desktop,
            **kwargs,
        )

    def _static_or_explicit_ledger(self, ledger: ResourceLedger | None, *, caller: str) -> ResourceLedger | None:
        if ledger is not None:
            return ledger
        if isinstance(self.ledger, ResourceLedger):
            return self.ledger
        if callable(self.ledger):
            raise UserError(
                f'`DockerContainer.{caller}()` requires an explicit `ledger=` argument when `self.ledger` is a per-run callable.'
            )
        return None

    def backend(
        self,
        ref: WorkspaceRef,
        *,
        ledger: ResourceLedger | None = None,
    ) -> DockerContainerBackend:
        """Attach lazily to an existing container by ref, starting it on first use if it is stopped.

        Forwards a static `self.ledger` automatically (or uses an explicit `ledger=` override) so resumed
        containers reconcile unattached entries and refuse entries claimed for release even outside a run.
        Raises `UserError` if `self.ledger` is a per-run callable and `ledger=` is not passed.
        """
        active_ledger = self._static_or_explicit_ledger(ledger, caller='backend')
        return DockerContainerBackend(
            ref=ref,
            working_dir=self.working_dir,
            env=self.env,
            executable=self._executable_path,
            desktop=self.desktop,
            ledger=active_ledger,
        )

    async def destroy(self, ref: WorkspaceRef, *, ledger: ResourceLedger | None = None) -> None:
        """Remove a container and its anonymous volumes, whether it is running or not.

        If `ledger` (or a static `self.ledger`) is configured, looks up the matching ledger entry,
        verifies the connected daemon matches the entry's `daemon_id` via `verify_daemon_id`, claims
        the entry (retrying on concurrent updates), removes the container via `remove_container`, and
        closes the entry (leaving an unattached entry open as `releasing=True` when no container was
        found yet so a late create is still swept). Leaves the entry untouched if the daemon does not
        match. Raises `UserError` if `self.ledger` is a per-run callable and `ledger=` is not passed.
        """
        check_provider(ref, PROVIDER)
        active_ledger = self._static_or_explicit_ledger(ledger, caller='destroy')
        if active_ledger is not None:

            async def _lookup() -> ResourceEntry | None:
                found = await active_ledger.get(ref.id)
                return found if found is not None and found.provider == PROVIDER else None

            async def _verify(entry: ResourceEntry) -> None:
                parsed = _docker_ledger_data_adapter.validate_python(entry.data)
                await verify_daemon_id(
                    parsed['daemon_id'], executable=self._executable_path, container_name=parsed['name']
                )

            claimed = await claim_for_destroy(active_ledger, _lookup, _verify)
            if claimed is not None:
                entry, claimed_rev = claimed
                parsed = _docker_ledger_data_adapter.validate_python(entry.data)
                outcome = await remove_container(
                    parsed['name'], executable=self._executable_path, expected_daemon_id=parsed['daemon_id']
                )
                # If an unattached create was not found yet, leave the claimed entry open so a late container
                # created by the daemon after `destroy()` is still swept after `min_unattached_age`.
                if outcome == 'released' or entry.attached:
                    await active_ledger.close(entry.key, expected_revision=claimed_rev)
                return
        await remove_container(ref.id, executable=self._executable_path)

    @property
    def provider(self) -> str:
        """Resource provider name (`'docker'`), matching `WorkspaceRef.provider`."""
        return PROVIDER

    async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
        """Remove a Docker container from a [`ResourceEntry`][pydantic_ai_harness.resource_ledger.ResourceEntry].

        Validates `entry.provider == 'docker'` and verifies the connected Docker daemon matches
        the recorded `daemon_id`, raising `WorkspaceError` on a mismatch so a sweeper on another
        host or context cannot close an entry for a live container.
        """
        if entry.provider != self.provider:
            raise ValueError(f'unsupported resource provider {entry.provider!r}; expected {self.provider!r}')
        parsed = _docker_ledger_data_adapter.validate_python(entry.data)
        return await remove_container(
            parsed['name'],
            executable=self._executable_path,
            expected_daemon_id=parsed['daemon_id'],
        )

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        return authority_workspace(self._run_backend(ctx, ref=ref), self.authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it creates or attaches on first use."""
        if ref is not None:
            if ref.provider != PROVIDER:
                return None
            # Pass the ledger even when resuming by `ref` so an earlier run whose `attach` failed completes
            # attachment on resume and cannot be swept while still in use.
            ledger, owner = resource_scope(ctx, self.ledger, self.resource_owner)
            return DockerContainerBackend(
                ref=ref,
                working_dir=self.working_dir,
                env=self.env,
                executable=self._executable_path,
                desktop=self.desktop,
                ledger=ledger,
                owner=owner,
            )
        if self.image is None and not self.desktop:
            return None
        ledger, owner = resource_scope(ctx, self.ledger, self.resource_owner)
        return DockerContainerBackend(
            image=self.image,
            working_dir=self.working_dir,
            env=self.env,
            allow_internet_access=self.allow_internet_access,
            docker_args=self.docker_args,
            executable=self._executable_path,
            desktop=self.desktop,
            ledger=ledger,
            owner=owner,
        )
