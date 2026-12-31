"""Capability that supplies a Modal sandbox as an agent run's workspace."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from pydantic import StringConstraints, TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import Authority
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness._workspace import authority_workspace
from pydantic_ai_harness._workspace_provider import (
    check_integer,
    check_provider,
    check_working_dir,
    claim_for_destroy,
    reject_defer_loading,
    resource_scope,
    workspace_authority,
)
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.modal_sandbox._backend import (
    DEFAULT_APP_NAME,
    DEFAULT_SANDBOX_TIMEOUT,
    MAX_SANDBOX_TIMEOUT,
    MIN_SANDBOX_TIMEOUT,
    ModalSandboxBackend,
    terminate_named_sandbox,
    terminate_sandbox,
    verify_modal_app,
)
from pydantic_ai_harness.resource_ledger import (
    HoldsResources,
    ReleaseOutcome,
    ResourceEntry,
    ResourceLedger,
    ResourceOwner,
)

if TYPE_CHECKING:
    import modal

UPGRADE_DOCS_URL = 'https://pydantic.dev/docs/ai/harness/modal-sandbox/#upgrading-from-the-previous-modalsandbox'

# The tools of `Shell` and `FileSystem`, which run against `ctx.workspace`. A run with none of these
# names most likely has no way to reach the sandbox; custom tools by other names are not detected.
_WORKSPACE_TOOL_NAMES = frozenset(
    {
        'run_command',
        'start_command',
        'check_command',
        'stop_command',
        'shell',
        'read_file',
        'write_file',
        'edit_file',
        'list_directory',
        'search_files',
        'find_files',
        'create_directory',
        'file_info',
        'list_files',
        'grep',
    }
)


class ModalSandboxNoToolsWarning(UserWarning):
    """Warned once per `ModalSandbox` when a run has no `Shell` or `FileSystem` tool to use the sandbox.

    Pass `ModalSandbox(warn_if_no_tools=False)`, or filter this category, when only your own tools use it.
    """


_LIFETIME_NOTE = (
    'The sandbox is no longer terminated when the run ends: it keeps running, and billing, until its '
    '`sandbox_timeout` (24 hours by default) ends it. Set `idle_timeout=...`, or terminate it with '
    '`await ModalSandbox().destroy(result.workspace.ref)`.'
)


def _no_workspace_tools_message(agent_name: str | None) -> str:
    # Naming the agent tells the user which of several agents lacks the tools.
    run = 'this run' if agent_name is None else f'this run of agent {agent_name!r}'
    return (
        "`ModalSandbox` supplies the Modal sandbox as the run's `ctx.workspace` and registers no tools of its own, "
        f'and {run} has no `Shell` or `FileSystem` tool. Add `Coder()`, or `Shell()` and/or `FileSystem()`, '
        'alongside it. If your own code or tools use `ctx.workspace`, pass `ModalSandbox(warn_if_no_tools=False)` '
        f'to silence this warning. {_LIFETIME_NOTE} See {UPGRADE_DOCS_URL}'
    )


_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]


class _ModalLedgerData(TypedDict):
    app_name: _NonEmptyStr
    app_id: _NonEmptyStr
    name: _NonEmptyStr
    environment: NotRequired[str]
    sandbox_id: NotRequired[_NonEmptyStr]


_modal_ledger_data_adapter = TypeAdapter(_ModalLedgerData)


@dataclass(kw_only=True, init=False)
class ModalSandbox(AbstractCapability[AgentDepsT], HoldsResources):
    """Supply a Modal sandbox as the run's workspace.

    A run with an explicit `WorkspaceRef` attaches to that sandbox. Without a reference, the
    first workspace operation creates a fresh Modal sandbox. Pydantic AI does not terminate the
    sandbox; terminating it is the application's job.

    The capability registers no tools. Pair it with `Coder`, or with `Shell` and `FileSystem`,
    which run their tools in the workspace, or write tools of your own that use it. Shell
    commands run under `sh -c` in the sandbox's shell environment.
    """

    image: str | modal.Image | None = None
    """Image a newly created sandbox runs: a registry tag, or a `modal.Image`; `None` is Debian slim with Python 3.12, `git`, and `ripgrep`."""

    app_name: str = DEFAULT_APP_NAME
    """Modal app used when creating a sandbox."""

    environment_name: str | None = None
    """Optional Modal environment name; required when passing a custom `client=` alongside a `ledger` in a process that sets `MODAL_ENVIRONMENT`."""

    create_app_if_missing: bool = True
    """Whether Modal may create the app."""

    sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT
    """Total lifetime of a newly created sandbox, in seconds (Modal's `timeout`). Defaults to Modal's maximum, 24 hours."""

    idle_timeout: int | None = None
    """Seconds without activity after which Modal terminates a newly created sandbox; `None` never does."""

    allow_internet_access: bool = True
    """Whether a newly created sandbox can reach the network (Modal's `block_network` when `False`)."""

    working_dir: str | None = None
    """Absolute directory commands start in and relative paths resolve against; when `None`, `/root` on the
    default image, otherwise the image's own working directory."""

    env: Mapping[str, str] | None = field(default=None, repr=False)
    """Environment variables every command in the sandbox gets; a command's own `env` is layered on top."""

    desktop: bool | tuple[int, int] = False
    """Give the sandbox a graphical display, for [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True`
    for 1280x800, or its `(width, height)`."""

    client: modal.Client | None = None
    """The `modal.Client` to create, attach and destroy with, such as one from `modal.Client.from_credentials`;
    Modal's client from the environment or config when `None`. A spec cannot set it.

    To use different credentials for each user, supply the workspace from a capability of your own, which can build
    the client from the run's `deps` and pass it to `ModalSandboxBackend`.
    """

    warn_if_no_tools: bool = True
    """Warn, once per `ModalSandbox` instance, when none of a run's tools has a `Shell` or `FileSystem` tool name.

    Only tool names are checked, so custom tools that reach the sandbox under other names do not count. With
    `desktop`, the `computer` tool of `ComputerUse` counts too.

    Set it to `False` for agents that reach the sandbox only from their own tools or hooks.
    """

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

    ledger: ResourceLedger | Callable[[RunContext[AgentDepsT]], ResourceLedger | None] | None = field(
        default=None, repr=False, compare=False
    )
    """Optional [`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger] (or per-run factory) to record
    sandboxes before creation and attach their IDs afterward, for crash-safe cleanup via [`release`][pydantic_ai_harness.modal_sandbox.ModalSandbox.release].
    A spec cannot set it."""

    resource_owner: Callable[[RunContext[AgentDepsT]], ResourceOwner] | None = field(
        default=None, repr=False, compare=False
    )
    """Optional per-run factory for the [`ResourceOwner`][pydantic_ai_harness.resource_ledger.ResourceOwner] recorded in
    `ledger`; defaults to `ResourceOwner('conversation', ctx.conversation_id)`. Requires `ledger` to be set.
    A spec cannot set it."""

    _warned_no_tools: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether this instance has already warned that the run has no workspace tools."""

    def __init__(
        self,
        *,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
        image: str | modal.Image | None = None,
        app_name: str = DEFAULT_APP_NAME,
        environment_name: str | None = None,
        create_app_if_missing: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        idle_timeout: int | None = None,
        allow_internet_access: bool = True,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        desktop: bool | tuple[int, int] = False,
        warn_if_no_tools: bool = True,
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
        client: modal.Client | None = None,
        ledger: ResourceLedger | Callable[[RunContext[AgentDepsT]], ResourceLedger | None] | None = None,
        resource_owner: Callable[[RunContext[AgentDepsT]], ResourceOwner] | None = None,
    ) -> None:
        reject_defer_loading('ModalSandbox', defer_loading)
        if resource_owner is not None and ledger is None:
            raise UserError('`resource_owner` requires `ledger` to be set.')
        # Checked here rather than when the backend first creates a sandbox, so a bad value fails
        # where it is written instead of at the first workspace operation of some later run.
        if type(sandbox_timeout) is not int or not MIN_SANDBOX_TIMEOUT <= sandbox_timeout <= MAX_SANDBOX_TIMEOUT:
            raise UserError(
                f'sandbox_timeout must be an integer between {MIN_SANDBOX_TIMEOUT} and {MAX_SANDBOX_TIMEOUT} '
                f'seconds, got {sandbox_timeout!r}.'
            )
        check_integer('idle_timeout', idle_timeout, optional=True)
        if type(allow_internet_access) is not bool:
            raise UserError(f'allow_internet_access must be a bool, got {allow_internet_access!r}.')
        check_working_dir(working_dir)
        authority = workspace_authority('ModalSandbox', authority, path_authority, stacklevel=2)
        checked_desktop_size(desktop)
        self.id = id
        self.description = description
        self.defer_loading = defer_loading
        self.image = image
        self.app_name = app_name
        self.environment_name = environment_name
        self.create_app_if_missing = create_app_if_missing
        self.sandbox_timeout = sandbox_timeout
        self.idle_timeout = idle_timeout
        self.allow_internet_access = allow_internet_access
        self.working_dir = working_dir
        self.env = env
        self.client = client
        self.desktop = desktop
        self.warn_if_no_tools = warn_if_no_tools
        self.authority = authority  # pyright: ignore[reportIncompatibleVariableOverride]
        self.path_authority = None
        self.ledger = ledger
        self.resource_owner = resource_owner
        self._warned_no_tools = False

    @classmethod
    def from_spec(
        cls,
        *,
        id: str | None = None,
        description: str | None = None,
        image: str | None = None,
        app_name: str = DEFAULT_APP_NAME,
        environment_name: str | None = None,
        create_app_if_missing: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        idle_timeout: int | None = None,
        allow_internet_access: bool = True,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        desktop: bool | tuple[int, int] = False,
        warn_if_no_tools: bool = True,
        authority: Authority | Mapping[str, Authority] = 'operator',
        path_authority: Mapping[str, Authority] | None = None,
        **kwargs: Any,
    ) -> ModalSandbox[Any]:
        """Build from an agent spec, naming the fields a spec can express.

        Core reads this signature to generate the spec's JSON schema. Inherited, core falls back
        to the variadic base `from_spec`, because `__init__`'s `modal.Image` hint is a
        `TYPE_CHECKING` import, and publishes only the bare `'ModalSandbox'`. A spec names an
        image by its registry tag. `**kwargs` reaches
        `__init__` unchanged, so `defer_loading` keeps its refusal.
        """
        for unsupported in ('ledger', 'resource_owner'):
            if unsupported in kwargs:
                raise UserError(f'`ModalSandbox` spec cannot set `{unsupported}`.')
        return cls(
            id=id,
            description=description,
            image=image,
            app_name=app_name,
            environment_name=environment_name,
            create_app_if_missing=create_app_if_missing,
            sandbox_timeout=sandbox_timeout,
            idle_timeout=idle_timeout,
            allow_internet_access=allow_internet_access,
            working_dir=working_dir,
            env=env,
            desktop=desktop,
            warn_if_no_tools=warn_if_no_tools,
            **kwargs,
            authority=authority,
            path_authority=path_authority,
        )

    def _static_or_explicit_ledger(self, ledger: ResourceLedger | None, *, caller: str) -> ResourceLedger | None:
        if ledger is not None:
            return ledger
        if isinstance(self.ledger, ResourceLedger):
            return self.ledger
        if callable(self.ledger):
            raise UserError(
                f'`ModalSandbox.{caller}()` requires an explicit `ledger=` argument when `self.ledger` is a per-run callable.'
            )
        return None

    def backend(
        self,
        ref: WorkspaceRef,
        *,
        ledger: ResourceLedger | None = None,
    ) -> ModalSandboxBackend:
        """Construct a backend for a stored Modal ref without opening the sandbox.

        Forwards a static `self.ledger` automatically (or uses an explicit `ledger=` override) so resumed
        sandboxes reconcile unattached entries and refuse entries claimed for release even outside a run.
        Raises `UserError` if `self.ledger` is a per-run callable and `ledger=` is not passed.
        """
        active_ledger = self._static_or_explicit_ledger(ledger, caller='backend')
        return ModalSandboxBackend(
            ref=ref,
            app_name=self.app_name,
            environment_name=self.environment_name,
            working_dir=self.working_dir,
            env=self.env,
            desktop=self.desktop,
            client=self.client,
            ledger=active_ledger,
        )

    async def destroy(self, ref: WorkspaceRef, *, ledger: ResourceLedger | None = None) -> None:
        """Terminate a sandbox by ID without running commands or restoring its workspace.

        A sandbox that no longer exists is already gone, so destroying it returns quietly.
        If `ledger` (or a static `self.ledger`) is configured, looks up the matching attached ledger entry
        by `resource_id`, verifies the account/app via `verify_modal_app`, claims the entry (retrying on
        concurrent updates), terminates via `release()`, and closes the entry; leaves the entry untouched
        if the client does not match. Unattached entries (which have no `resource_id` yet) are cleaned up
        by `release_owner_resources` or `sweep_abandoned_resources`. Raises `UserError` if `self.ledger`
        is a per-run callable and `ledger=` is not passed.
        """
        check_provider(ref, 'modal')
        active_ledger = self._static_or_explicit_ledger(ledger, caller='destroy')
        if active_ledger is not None:

            async def _lookup() -> ResourceEntry | None:
                return await active_ledger.find_by_resource_id(provider='modal', resource_id=ref.id)

            async def _verify(entry: ResourceEntry) -> None:
                parsed = _modal_ledger_data_adapter.validate_python(entry.data)
                env_name = parsed.get('environment') or ''
                await verify_modal_app(
                    parsed['app_name'], parsed['app_id'], environment_name=env_name, client=self.client
                )

            claimed = await claim_for_destroy(active_ledger, _lookup, _verify)
            if claimed is not None:
                entry, claimed_rev = claimed
                await self.release(entry)
                await active_ledger.close(entry.key, expected_revision=claimed_rev)
                return
        await terminate_sandbox(ref.id, client=self.client)

    @property
    def provider(self) -> str:
        """Resource provider name (`'modal'`), matching `WorkspaceRef.provider`."""
        return 'modal'

    async def release(self, entry: ResourceEntry) -> ReleaseOutcome:
        """Terminate a Modal sandbox from a [`ResourceEntry`][pydantic_ai_harness.resource_ledger.ResourceEntry].

        Validates `entry.provider == 'modal'` and verifies `(app_name, environment)` resolves to the
        recorded `app_id` (unique across Modal workspaces and environments, and stable across token
        rotations) so a misconfigured sweeper raises instead of treating a lookup miss as deleted.
        When `sandbox_id` is present, terminates by ID and, if that sandbox is already gone, also
        checks `(app_name, name)` so a replacement sandbox created under the same name is never missed.
        """
        if entry.provider != self.provider:
            raise ValueError(f'unsupported resource provider {entry.provider!r}; expected {self.provider!r}')
        parsed = _modal_ledger_data_adapter.validate_python(entry.data)
        env_name = parsed.get('environment') or ''
        await verify_modal_app(parsed['app_name'], parsed['app_id'], environment_name=env_name, client=self.client)
        if sandbox_id := parsed.get('sandbox_id'):
            outcome = await terminate_sandbox(sandbox_id, check_running=True, client=self.client)
            if outcome == 'released':
                return 'released'
            # If the previously attached sandbox already exited, a retry under the same create name may
            # have provisioned a replacement before crashing prior to `attach`. Check by name too.
            return await terminate_named_sandbox(
                parsed['app_name'],
                parsed['name'],
                environment_name=env_name or None,
                client=self.client,
            )
        return await terminate_named_sandbox(
            parsed['app_name'],
            parsed['name'],
            environment_name=env_name or None,
            client=self.client,
        )

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """The backend for this run, in an `AuthorityWorkspace` when `authority` asks for one."""
        return authority_workspace(self._run_backend(ctx, ref=ref), self.authority)

    def _run_backend(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Build a backend without performing Modal I/O."""
        if ref is not None and ref.provider != 'modal':
            return None
        # Pass the ledger even when resuming by `ref` so a previous run whose `attach` failed completes
        # attachment on resume and cannot be swept while still in use.
        ledger, owner = resource_scope(ctx, self.ledger, self.resource_owner)
        return ModalSandboxBackend(
            ref=ref,
            image=self.image,
            app_name=self.app_name,
            environment_name=self.environment_name,
            create_app_if_missing=self.create_app_if_missing,
            sandbox_timeout=self.sandbox_timeout,
            idle_timeout=self.idle_timeout,
            allow_internet_access=self.allow_internet_access,
            working_dir=self.working_dir,
            env=self.env,
            client=self.client,
            desktop=self.desktop,
            ledger=ledger,
            owner=owner,
        )

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        # The previous `ModalSandbox` registered its own tools, so `ModalSandbox(image=...)` on its
        # own still builds but now leaves the model without the sandbox. This is the earliest hook
        # that sees the run's tools; it warns once per instance and never changes the tools.
        sandbox_tool_names = _WORKSPACE_TOOL_NAMES | {'computer'} if self.desktop else _WORKSPACE_TOOL_NAMES
        if (
            self.warn_if_no_tools
            and not self._warned_no_tools
            and not any(
                tool.name == name or tool.name.endswith(f'_{name}') for tool in tool_defs for name in sandbox_tool_names
            )
        ):
            self._warned_no_tools = True
            agent_name = ctx.agent.name if ctx.agent is not None else None
            warnings.warn(
                _no_workspace_tools_message(agent_name),
                ModalSandboxNoToolsWarning,
                stacklevel=2,
            )
        return tool_defs
