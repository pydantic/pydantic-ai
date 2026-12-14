"""Capability that supplies an OpenSandbox sandbox to an agent run."""

from __future__ import annotations

from collections.abc import Mapping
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
    check_provider,
    check_working_dir,
    reject_defer_loading,
    workspace_authority,
)
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.opensandbox_sandbox._backend import (
    NETWORK_POLICY_CONFLICT,
    PROVIDER,
    OpenSandboxBackend,
    destroy_sandbox,
)

if TYPE_CHECKING:
    from opensandbox.config import ConnectionConfig
    from opensandbox.models.sandboxes import NetworkPolicy

    from pydantic_ai.agent import AgentRunResult


class _SuppliedBackend(OpenSandboxBackend):
    """The backend `OpenSandbox` built for one run; the capability closes it when that run ends."""

    def __init__(self, *, run_id: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.run_id = run_id
        # Until a run claims it, nothing closes this backend: Temporal builds one per activity and
        # drops it, so it closes its transport after each operation instead.
        self._close_after_operation = True

    def claim(self, owned: bool) -> None:
        """Keep the transport open across operations while the run that closes it is in progress."""
        self._close_after_operation = not owned


@dataclass(kw_only=True)
class OpenSandbox(AbstractCapability[AgentDepsT]):
    """Supply an [OpenSandbox](https://open-sandbox.ai) sandbox as the run's workspace, created on first use.

    ```python {test="skip"}
    from pydantic_ai import Agent
    from pydantic_ai_harness import Coder, OpenSandbox

    agent = Agent('anthropic:claude-opus-5-5', capabilities=[OpenSandbox(image='python:3.13-slim'), Coder()])
    ```

    With an `image`, a run with no reference creates a fresh sandbox on your OpenSandbox server, on whichever
    runtime it uses (Docker or Kubernetes). Pass a `WorkspaceRef` to attach to a sandbox created earlier.
    Ending a run does not delete the sandbox: remove it with
    [`destroy`][pydantic_ai_harness.opensandbox_sandbox.OpenSandbox.destroy],
    or set `sandbox_timeout`. Commands run as the image's user. Outbound network access follows the server's
    policy unless `allow_internet_access=False` or `network_policy` sets one for a new sandbox.

    This capability supplies the workspace only. Compose it with capabilities that use it, such as `Coder`,
    `Shell`, and `FileSystem`. See [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/) for more.
    """

    image: str | None = None
    """The image for a new sandbox, such as `'python:3.13-slim'`; it needs a POSIX `sh` and the usual file utilities.

    Without one, the capability only attaches to and destroys sandboxes by ref, and leaves a run without a ref
    to the agent's other workspace capabilities.
    """

    connection: ConnectionConfig | None = field(default=None, repr=False)
    """The `opensandbox.config.ConnectionConfig` for your server. When `None`, each run reads
    `OPEN_SANDBOX_DOMAIN` and `OPEN_SANDBOX_API_KEY`, and an `https://` domain applies to command and file
    requests too. A config you pass is used as given: set `protocol='https'` on it for an encrypted connection.
    On Kubernetes without the ingress gateway, pass `ConnectionConfig(use_server_proxy=True)`."""

    resource: Mapping[str, str] | None = None
    """Resource limits for a new sandbox, such as `{'cpu': '500m', 'memory': '1Gi'}`; `None` keeps the SDK's
    default of one CPU and 2 GiB."""

    allow_internet_access: bool = True
    """Whether a new sandbox keeps the server's network policy. `False` requests deny-all egress.

    Requires the server's egress sidecar; direct IP connections are blocked only in `dns+nft` mode, not the
    default DNS-only mode. Does not change the policy of an attached sandbox. Leave it `True` when you pass
    `network_policy`.
    """

    network_policy: NetworkPolicy | None = None
    """The SDK's `NetworkPolicy` for a new sandbox, passed to `Sandbox.create` unchanged; a spec cannot set it.
    Does not change the policy of an attached sandbox."""

    secure_access: bool = False
    """Ask the server to turn on Secure Access for a new sandbox.

    The server's ingress gateway and proxy then require the sandbox's token on its endpoints; requests that reach
    the pod directly are not checked. Requires Kubernetes with an ingress gateway; Docker rejects `True`. The SDK
    fetches the token with the server API key and sends it automatically, including after attaching. Does not
    change the setting of an attached sandbox.
    """

    sandbox_timeout: int | None = None
    """Seconds a sandbox may go unused before the server deletes it, files included. Every operation renews it as it
    starts, so a single command must finish within it. `None` keeps it until it is destroyed."""

    working_dir: str | None = '/workspace'
    """Absolute directory commands start in and relative paths resolve against, created on first use if
    missing; `None` uses the image's own."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command gets, also in an attached sandbox; a command's `env` is layered on
    top. Nothing is read from the host."""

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

    desktop: bool | tuple[int, int] = False
    """Give the sandbox a graphical display, for [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True`
    for 1280x800, or its `(width, height)`. The first use installs the display's programs with `apt-get` when the
    image's user is root; passwordless `sudo` works only where the server allows it."""

    def __post_init__(self) -> None:
        reject_defer_loading('OpenSandbox', self.defer_loading)
        # Checked here rather than at the first workspace operation, so a bad value fails where it is written.
        check_working_dir(self.working_dir)
        self.authority = workspace_authority('OpenSandbox', self.authority, self.path_authority)
        self.path_authority = None
        check_integer('sandbox_timeout', self.sandbox_timeout, optional=True)
        check_env(self.env)
        checked_desktop_size(self.desktop)
        if self.network_policy is not None and not self.allow_internet_access:
            raise UserError(NETWORK_POLICY_CONFLICT)

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        image: str | None = None,
        resource: Mapping[str, str] | None = None,
        allow_internet_access: bool = True,
        secure_access: bool = False,
        sandbox_timeout: int | None = None,
        working_dir: str | None = '/workspace',
        env: Mapping[str, str] | None = None,
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
        desktop: bool | tuple[int, int] = False,
        **kwargs: Any,
    ) -> OpenSandbox[Any]:
        """Build from an agent spec using fields expressible in JSON.

        An explicit signature keeps the SDK's `ConnectionConfig` annotation from hiding the configuration
        schema. Specs use the server connection from the environment; pass `connection` in Python instead.
        """
        return cls(
            id=id,
            description=description,
            image=image,
            resource=resource,
            allow_internet_access=allow_internet_access,
            secure_access=secure_access,
            sandbox_timeout=sandbox_timeout,
            working_dir=working_dir,
            env=env,
            **kwargs,
            authority=authority,
            path_authority=path_authority,
            desktop=desktop,
        )

    def backend(self, ref: WorkspaceRef) -> OpenSandboxBackend:
        """Construct a lazy backend for an existing sandbox."""
        return OpenSandboxBackend(
            ref=ref,
            connection=self.connection,
            working_dir=self.working_dir,
            env=self.env,
            sandbox_timeout=self.sandbox_timeout,
            desktop=self.desktop,
        )

    async def destroy(self, ref: WorkspaceRef) -> None:
        """Delete a sandbox by ID, files included; one that no longer exists returns quietly."""
        check_provider(ref, PROVIDER)
        await destroy_sandbox(ref.id, self.connection)

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        return authority_workspace(self._run_backend(ctx, ref=ref), self.authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build the backend for this run. No I/O here: it creates or attaches on first use."""
        if ref is not None and ref.provider != PROVIDER:
            return None
        if ref is None and self.image is None:
            return None
        return _SuppliedBackend(
            run_id=ctx.run_id,
            image=self.image if ref is None else None,
            ref=ref,
            connection=self.connection,
            working_dir=self.working_dir,
            env=self.env,
            resource=self.resource,
            allow_internet_access=self.allow_internet_access,
            network_policy=self.network_policy,
            secure_access=self.secure_access,
            sandbox_timeout=self.sandbox_timeout,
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
