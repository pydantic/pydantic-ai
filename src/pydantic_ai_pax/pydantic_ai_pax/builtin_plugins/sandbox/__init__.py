"""`/workspace PROVIDER`: run a new conversation in a sandbox, local or in the cloud, holding a copy of this checkout.

The sandbox gets the branch, its unpushed commits, and the uncommitted files (`seed`). By default its `git` and `gh`
act as the user's `gh` login: where the provider's proxy can add the token to requests for GitHub, the token
never enters the sandbox; elsewhere it is written into the sandbox. `/workspace github off` (the `workspace`
plugin's `github` setting) or `--no-github` on `/workspace PROVIDER` skips GitHub access completely, sending no
token to the sandbox or the proxy and copying the full checkout without an `origin` remote. A conversation stays
where its first turn ran: its history refers to files there.

The conversation's history records its sandbox: `/workspace` saves an exchange whose response names it
(`ModelResponse.workspace_ref`), as every later response does. Each run is handed that reference by Pydantic
AI, so a forked, resumed, or background conversation opens its own sandbox, whichever one is on screen.
A sandbox stays until `/workspace delete`, which keeps the history: a copy of the conversation may still use it.

`/computer-use` lets the model see and control the sandbox's desktop. The history records whether it is on
(`computer_use_on`). `/computer-use` before `/workspace` makes
the sandbox with a desktop. In a running sandbox it adds one where the provider can; where it cannot, it says how
to start a sandbox with one. The status row's `watch live ↗` opens the provider's own link to watch the desktop,
where it has one (`SupportsDesktopUrl`).

`/workspace bubblewrap` is the lighter option on Linux: it keeps every conversation where it is and runs the
agent's commands and file tools in a bubblewrap wrapper around this folder (`bubblewrap.py`).
"""

import asyncio
import logging
import re
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from time import monotonic
from typing import TypeGuard, get_args

import anyio
import anyio.lowlevel
from anyio import to_thread
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rich.console import RenderableType

from pydantic_ai import AgentStreamEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    DataCapabilityPart,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    UserSource,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    CommandResult,
    Workspace,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceRef,
    WrapperWorkspace,
)
from pydantic_ai.workspaces.workspace import workspace_layers
from pydantic_ai_harness.bubblewrap_sandbox import BubblewrapWorkspace
from pydantic_ai_pax.builtin_plugins.sandbox.bubblewrap import (
    BUBBLEWRAP_FEATURE,
    bubblewrap_missing,
    bubblewrapped,
    wrap_in_bubblewrap,
)
from pydantic_ai_pax.builtin_plugins.sandbox.computer_use import (
    COMPUTER_USE,
    DesktopComputerUse,
    computer_use_on,
    computer_use_state,
    render_computer_event,
)
from pydantic_ai_pax.builtin_plugins.sandbox.providers import PROVIDERS, GitHubCredential, SandboxProvider
from pydantic_ai_pax.builtin_plugins.sandbox.providers.base import (
    SANDBOX_ENV,
    SupportsDesktopUrl,
    give_github_login,
    ref_provider,
)
from pydantic_ai_pax.builtin_plugins.sandbox.seed import SandboxBackend, Snapshot, seed, snapshot
from pydantic_ai_pax.builtin_plugins.sandbox.trust_store import TRUST_ORDER, SandboxTrustStore
from pydantic_ai_pax.builtin_plugins.settings_rows import toggle_row
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import PERMISSIONS_SETTING
from pydantic_ai_pax.config.api_keys import load_keys
from pydantic_ai_pax.config.plugin_requirements import apply_requirements, stored_requirements
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.gh_cli import gh_token, gh_user
from pydantic_ai_pax.models.profiles import KEY_NAME
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnStart,
)
from pydantic_ai_pax.plugins.keys import choose_key
from pydantic_ai_pax.plugins.menus import FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.runtime.session import (
    ConversationWorkspace,
    LocalWrapper,
    ShellLineWorkspace,
    run_folder_authority,
)
from pydantic_ai_pax.ui.menus.dialogs import RUNNERS, TerminalDialogs
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import StatusLink, StatusSegment
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

__all__ = ('SandboxCommandPart', 'SandboxPlugin', 'SandboxSettings')


@dataclass(kw_only=True)
class SandboxCommandPart(
    DataCapabilityPart[str],
    namespace='pax',
    tag='pax_command',
    note='The accompanying {frame} names a Pax command the user ran, not a message to answer.',
):
    """`/workspace PROVIDER` or `/computer-use on|off`, saved where it changed the conversation's sandbox."""


class SandboxSettings(BaseModel):
    """The `workspace` plugin's settings; `/workspace bubblewrap on|off` and `/workspace github on|off` set them."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    bubblewrap: bool = Field(
        default=False,
        description=(
            "Run the agent's commands and file tools in a bubblewrap wrapper around the folder Pax works in, "
            'on Linux. Best effort, not a security boundary.'
        ),
    )
    github: bool = Field(
        default=True,
        description=(
            'Sign new sandboxes in to GitHub with your `gh` login. Off, no token goes to the sandbox or the '
            "provider's proxy, and the checkout is copied without an `origin` remote."
        ),
    )


def history_sandbox(messages: Sequence[ModelMessage]) -> WorkspaceRef | None:
    """The sandbox the history's latest response worked in, when a `/workspace` provider owns it."""
    response = next((message for message in reversed(messages) if isinstance(message, ModelResponse)), None)
    return _owned(response.workspace_ref if response is not None else None)


def _owned(ref: WorkspaceRef | None) -> WorkspaceRef | None:
    return ref if ref is not None and _owner(ref) is not None else None


def _owner(ref: WorkspaceRef) -> SandboxProvider | None:
    """The provider whose sandbox `ref` names; none for a `local` ref, this machine's own folder."""
    return next((provider for name, provider in PROVIDERS.items() if ref_provider(name) == ref.provider), None)


logger = logging.getLogger(__name__)

GITHUB_FEATURE = 'sandbox-github'
"""Feature name tagging `SandboxSettings.github` in `settings.db`, so older builds ignore it."""

SANDBOX_AUTHORITY = 'pax_sandbox_authority'
"""The `metadata` key of a sandbox run's responses, holding the lowest trust of the folders the conversation ran from."""

SANDBOX_GITHUB = 'pax_sandbox_github'
"""The `metadata` key of a sandbox run's responses when GitHub access was turned off (`False`)."""


def _github_disabled(messages: Sequence[ModelMessage]) -> bool:
    """Whether this conversation's sandbox was started with GitHub access off, as the history recorded it."""
    return any(
        isinstance(message, ModelResponse)
        and message.metadata is not None
        and message.metadata.get(SANDBOX_GITHUB) is False
        for message in reversed(messages)
    )


def _is_authority(value: object) -> TypeGuard[Authority]:
    return value in get_args(Authority)


def _recorded_authority(messages: Sequence[ModelMessage]) -> list[Authority]:
    """The trust of the folders the conversation's sandbox runs were made from, as the history recorded it.

    A value that isn't an authority level, as in a hand-edited saved session, is skipped: it can't raise the trust.
    """
    return [
        level
        for message in messages
        if isinstance(message, ModelResponse)
        and message.metadata
        and _is_authority(level := message.metadata.get(SANDBOX_AUTHORITY))
    ]


MINT_AHEAD = 10 * 60
"""How long before an expiring `watch live` link stops opening a new one is minted, so a click never meets a 401."""


@dataclass(kw_only=True)
class _Sandbox:
    """A sandbox this session made or opened, shared by every conversation whose history names it."""

    provider: SandboxProvider
    ref: WorkspaceRef
    env: dict[str, str] = field(default_factory=dict[str, str], repr=False)
    """What `request_env` gave while this session holds the sandbox, added to every command; kept out of `repr`."""
    desktop: bool = False
    """Whether `open` attaches the sandbox's desktop too, as `ComputerUse` needs."""
    backend: SandboxBackend | None = None
    deleted: bool = False
    watch_url: str | None = None
    """The provider's link to watch the desktop, which the status row shows; minted outside painting, never by it."""
    watch_expires: float | None = None
    """When `watch_url` stops opening, on the `monotonic` clock; `None` for a link that does not expire."""
    _detached: list[SandboxBackend] = field(default_factory=list[SandboxBackend], repr=False)
    """Backends `add_desktop` replaced, which `close` closes."""
    _authority: Authority = 'operator'
    """The lowest trust any run of this sandbox had while this session held it, which rewinding the history can't remove."""
    trust_unknown: bool = False
    """Whether `sessions.db` last failed to give this sandbox's saved trust."""
    _opening: threading.Lock = field(default_factory=threading.Lock, repr=False)
    """Held by `open`, which runs in worker threads too, so two never attach it at once."""

    def hold(self, *levels: Authority) -> Authority:
        """Lower the trust this sandbox is held to by `levels`, and return it; it never rises."""
        self._authority = min((self._authority, *levels), key=TRUST_ORDER.index)
        return self._authority

    def add_desktop(self) -> None:
        """Attach the desktop from the next `open` on, also when a history without one opened the sandbox first."""
        if not self.desktop:
            self.desktop = True
            if self.backend is not None:
                self._detached.append(self.backend)
                self.backend = None

    def open(self) -> SandboxBackend:
        """The workspace, attached on first use; `UserError` when it cannot be, so the run fails closed."""
        if self.deleted:
            raise UserError(
                f"This conversation's {self.provider.title} sandbox was deleted. Run /new to start another."
            )
        with self._opening:
            while (backend := self.backend) is None:
                desktop = self.desktop
                if (missing := self.provider.missing(desktop=desktop)) is not None:
                    raise UserError(f'This conversation runs in a {self.provider.title} sandbox. {missing}')
                self.backend = backend = self.provider.reopen(self.ref, desktop=desktop)
                # `add_desktop` doesn't wait for the lock: stored first, so it or this check detaches a backend made
                # without the desktop it added meanwhile, and the loop reopens with it.
                if desktop != self.desktop and self.backend is backend:
                    self._detached.append(backend)
                    self.backend = None
            # The backend this call settled on: `add_desktop` may have detached it since, for `close` to close.
            return backend

    async def attach(self) -> SandboxBackend:
        """`open`, in a worker thread until attached, as attaching reads the key store."""
        return self.open() if self.backend is not None else await to_thread.run_sync(self.open)

    async def close(self) -> None:
        """Close what the provider opened for the workspace; the next `open` reopens it. A failed close is logged."""
        for backend in await to_thread.run_sync(self._take_backends):
            try:
                await self.provider.close(backend)
            except Exception:
                logger.warning('Could not close %s sandbox %s', self.provider.title, self.ref.id, exc_info=True)

    def _take_backends(self) -> list[SandboxBackend]:
        """Forget the open backends, once an `open` still running in a worker has attached its own."""
        with self._opening:
            backends = [*self._detached, *([self.backend] if self.backend is not None else [])]
            self.backend, self._detached = None, []
            return backends


@dataclass
class _ConversationSandbox(ConversationWorkspace[None]):
    """Supplies the run's workspace when the run's history names a sandbox."""

    plugin: 'SandboxPlugin' = field(repr=False)
    id: str | None = field(default='conversation_sandbox', kw_only=True)

    def supplies(self, messages: Sequence[ModelMessage]) -> bool:
        return history_sandbox(messages) is not None

    async def attach(self, messages: Sequence[ModelMessage]) -> None:
        ref = history_sandbox(messages)
        assert ref is not None  # Pax attaches only while `supplies` is true.
        await self.plugin.sandbox(ref, messages).attach()

    def get_instructions(self) -> Callable[[RunContext[None]], InstructionPart]:
        """Where the tools run; a change, such as `/workspace bubblewrap` or `/permissions full`, is appended."""
        return lambda ctx: InstructionPart(self._instructions(ctx), dynamic=True, name='workspace', on_change='append')

    _BUBBLEWRAP_NAME = 'the bubblewrap wrapper'

    def local_wrapper(self) -> LocalWrapper[None] | None:
        return wrap_in_bubblewrap if self.plugin.bubblewrap() else None

    def local_wrapper_name(self) -> str | None:
        return self._BUBBLEWRAP_NAME if self.plugin.bubblewrap() else None

    def local_shell_line_workspace(self, local: WorkspaceBackend) -> ShellLineWorkspace:
        return ShellLineWorkspace(workspace=bubblewrapped(local), name=self._BUBBLEWRAP_NAME)

    def _instructions(self, ctx: RunContext[None]) -> str:
        if (ref := _owned(ctx.workspace.ref)) is None:
            return BUBBLEWRAP_INSTRUCTIONS if BubblewrapWorkspace in workspace_layers(ctx.workspace) else ''
        provider = self.plugin.sandbox(ref, ctx.messages).provider
        desktop = ''
        if computer_use_on(ctx.messages):
            desktop = (
                ' The sandbox also has a desktop, which you see and control with the `computer` tool.'
                if self.plugin.full_access()
                else ' The sandbox also has a desktop, but the `computer` tool for it works only once the user '
                'runs /permissions full.'
            )
        if _github_disabled(ctx.messages):
            return (
                f'Your shell and file tools run in a {provider.title} sandbox. {provider.working_dir} '
                "is a copy of the user's checkout, made when this conversation started; changes there stay in the "
                "sandbox and do not modify the user's files on their machine. GitHub access is off for this sandbox: "
                'it has no GitHub token and no origin remote. Never run `gh auth login`.' + desktop
            )
        return (
            f'Your shell and file tools run in a {provider.title} sandbox. {provider.working_dir} '
            "is a copy of the user's checkout, made when this conversation started; the user sees changes there "
            'only once they are pushed. If the user had a gh login when the sandbox was made, git, and gh if it is '
            'installed, are signed in to GitHub as the user'
            + (
                ', with a token saved in the sandbox, which anything run there can read; leave GH_TOKEN unset. '
                if provider.token_in_sandbox
                else ' through a proxy outside the sandbox, so the sandbox holds only a stand-in for the token, '
                'which the proxy replaces. '
            )
            + 'Otherwise the copy has no GitHub access and no origin remote. Never run `gh auth login`.'
            + desktop
        )

    def get_toolset(self) -> FunctionToolset[None] | None:
        # The key picker needs a terminal; a session without one, such as one the browser runs, gets no tool.
        if not self.plugin.host.console.is_terminal:
            return None
        toolset = FunctionToolset[None]()
        toolset.add_function(self.request_env, prepare=_in_sandbox)
        return toolset

    async def request_env(self, ctx: RunContext[None], name: str, reason: str) -> str:
        """Ask the user for a key a command needs, such as an API key, and set it as environment variable `name`.

        Call it when a command fails for want of a key or token. Never ask the user to paste one in the chat.
        The value never reaches you; the variable goes to every command you start afterwards.

        Args:
            ctx: Framework-provided run context.
            name: The environment variable the command reads, such as ANTHROPIC_API_KEY.
            reason: What it is for, in a few words the user reads, such as 'run the eval script'.
        """
        if re.fullmatch(KEY_NAME, name) is None:
            return f'{name!r} is not an environment variable name: use capitals, digits, and underscores.'
        if name in _SET_BY_PAX:
            return f'Pax sets {name} in the sandbox itself, so it cannot be replaced.'
        ref = _owned(ctx.workspace.ref)
        assert ref is not None  # `_in_sandbox` offers the tool only there.
        async with self.plugin.host.full_screen():
            key = await choose_key(
                name=name,
                # The model wrote `reason`: escaped, so control characters cannot redraw the question the user answers.
                label=f'The agent asks for {name} to {terminal_text(reason, keep="")}. '
                'Anything run in the sandbox can read it.',
                dialogs=TerminalDialogs(RUNNERS),
            )
        if key is None:
            return f'The user did not give {name}.'
        saved = (await to_thread.run_sync(load_keys)).get(key.name)
        if saved is None:  # Deleted in `/keys` since the picker showed it.
            return f'The user did not give {name}.'
        self.plugin.sandbox(ref, ctx.messages).env[name] = saved.get_secret_value()
        return (
            f'{name} is set for every command started from now on, until Pax restarts; ask again if a command '
            'then finds it missing. Restart a server started before it.'
        )

    def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        conversation = self.plugin.host.conversation
        messages = ctx.messages
        if ref is None and ctx.conversation_id == conversation.conversation_id:
            # A run of the conversation on screen without its history, such as a Monty cell or a task prompt.
            messages = conversation.messages
            ref = history_sandbox(messages)
        return None if (ref := _owned(ref)) is None else self._workspace(ref, messages)

    async def before_run(self, ctx: RunContext[None]) -> None:
        """Save the trust the run's sandbox is held to before the model sees anything, so a failed run saves it too."""
        if (ref := _owned(ctx.workspace.ref)) is not None:
            await self.plugin.sync_trust(ref, run_folder_authority(), *_recorded_authority(ctx.messages))
            # Another session may have lowered it since the workspace was attached, which capabilities already read.
            held = self.plugin.sandbox(ref, ctx.messages).hold()
            if TRUST_ORDER.index(held) < TRUST_ORDER.index(ctx.workspace.authority):
                raise UserError(
                    "Another session lowered this sandbox's trust as the run started: send the prompt again."
                )

    async def after_model_request(
        self, ctx: RunContext[None], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        """Carry `COMPUTER_USE` and the trust the sandbox is held to to each new response.

        The sandbox holds a copy of the folder it was started from, so a conversation resumed from a more
        trusted folder must not raise its trust; the lowest one any run of it had is kept in the history.
        """
        del request_context
        if (ref := _owned(ctx.workspace.ref)) is None:
            return response
        sandbox = self.plugin.sandbox(ref, ctx.messages)
        metadata = {
            **(response.metadata or {}),
            SANDBOX_AUTHORITY: sandbox.hold(run_folder_authority(), *_recorded_authority(ctx.messages)),
        }
        if (state := computer_use_state(ctx.messages)) is not None:
            metadata[COMPUTER_USE] = state
        if _github_disabled(ctx.messages):
            metadata[SANDBOX_GITHUB] = False
        return replace(response, metadata=metadata)

    def shell_line_workspace(self, messages: Sequence[ModelMessage]) -> ShellLineWorkspace | None:
        if (ref := history_sandbox(messages)) is None:
            return None
        name = self.shell_line_workspace_name(messages)
        assert name is not None
        return ShellLineWorkspace(
            workspace=_TrustSavingWorkspace(self._workspace(ref, messages), save=partial(self.plugin.sync_trust, ref)),
            name=name,
        )

    def shell_line_workspace_name(self, messages: Sequence[ModelMessage]) -> str | None:
        if (ref := history_sandbox(messages)) is None:
            return None
        provider = _owner(ref)
        assert provider is not None
        return f'the {provider.title} sandbox'

    def _workspace(self, ref: WorkspaceRef, messages: Sequence[ModelMessage]) -> Workspace:
        """The sandbox `ref` names, with the variables `request_env` gave it; agent runs and `!` lines both use it."""
        sandbox = self.plugin.sandbox(ref, messages)
        # The provider's backend stays unwrapped on `_Sandbox`, as `provider.close` keys its clients by it.
        env = _EnvWorkspace(Workspace(sandbox.open()), env=sandbox.env, ref=sandbox.ref)
        # The sandbox holds a copy of the launch folder, so its files are as trusted as that folder is: as trusted
        # as the folder `/workspace` ran in, and never more than the folder this run is in.
        authority = sandbox.hold(run_folder_authority(), *_recorded_authority(messages))
        # Until `sessions.db` answers, its trust is unknown: held to none, but not recorded or saved as if a run had it.
        return AuthorityWorkspace(env, authority='none' if sandbox.trust_unknown else authority)


class _EnvWorkspace(WrapperWorkspace):
    """Adds the variables `request_env` gave the sandbox to every command, read as each one starts.

    It reports the sandbox's ref as `/workspace` recorded it, which responses carry, so `/workspace local`'s VMs stay
    apart from the harness's own `smol` and `boxlite` ones.
    """

    def __init__(self, wrapped: Workspace, *, env: Mapping[str, str], ref: WorkspaceRef) -> None:
        super().__init__(wrapped)
        self._env = env
        """The sandbox's own `env`, not a copy, so a grant mid-run reaches the run's later commands."""
        self._ref = ref

    @property
    def ref(self) -> WorkspaceRef:
        return self._ref

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        # The caller's own `env` wins, so a tool that sets a variable on purpose keeps it.
        return await super().run(command, shell=shell, env={**self._env, **(env or {})}, timeout=timeout, cwd=cwd)


class _TrustSavingWorkspace(WrapperWorkspace):
    """Saves the trust its sandbox is held to before each command, as a run does before it starts; for `!` lines."""

    def __init__(self, wrapped: Workspace, *, save: Callable[[], Awaitable[None]]) -> None:
        super().__init__(wrapped)
        self._save = save

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | None = None,
    ) -> CommandResult:
        await self._save()
        return await super().run(command, shell=shell, env=env, timeout=timeout, cwd=cwd)


BUBBLEWRAP_INSTRUCTIONS = (
    "Your shell and file tools run in a bubblewrap wrapper on the user's machine. They can write only inside the "
    'working directory and see the rest of the machine read-only. Each command gets its own empty /tmp and /run, '
    'so keep files that later commands need in the working directory. The network works as usual.'
)


class SandboxPlugin(Plugin[SandboxSettings]):
    """`/workspace PROVIDER` moves a new conversation into a sandbox; `/workspace` says where it runs.

    `/workspace bubblewrap` wraps this folder's commands in bubblewrap instead, keeping every conversation in place.
    """

    shapes_context = False

    # Tagged, so a build without a feature uses the default instead of failing to load `workspace`.
    requires = {'bubblewrap': [BUBBLEWRAP_FEATURE], 'github': [GITHUB_FEATURE]}

    def __init__(self, host: PluginHost[None], settings: SandboxSettings) -> None:
        super().__init__(host, settings)
        self._sandboxes: dict[WorkspaceRef, _Sandbox] = {}
        """Each sandbox this session made or opened."""
        self._trust_store = (
            None
            if host.settings_database is None
            else SandboxTrustStore(host.settings_database.with_name('sessions.db'))
        )
        self._bubblewrap_on = settings.bubblewrap
        """The saved `bubblewrap`, read again at each turn start, so a session follows `/workspace bubblewrap` in another."""
        self._github_on = settings.github
        """The saved `github`, read again at each turn start and before starting a sandbox, so sessions stay in sync."""
        self._armed_for: str | None = None
        """The conversation whose next `/workspace PROVIDER` gets a desktop, as `/computer-use` ran before it."""
        self._minting: dict[WorkspaceRef, asyncio.Task[None]] = {}
        """Each sandbox's background mint, so neither a resume nor a turn waits for its desktop to boot."""
        self._computer_use_cmd = Command.subcommands(
            'computer-use',
            "Let the model see and control the sandbox's desktop",
            {'on': lambda: self._computer_use(on=True), 'off': lambda: self._computer_use(on=False)},
            default=self._toggle_computer_use,
        )

    def get_capabilities(self) -> Sequence[AbstractCapability[None]]:
        return (
            _ConversationSandbox(self),
            DesktopComputerUse(full_access=self.full_access),
        )

    def full_access(self) -> bool:
        """Whether `/permissions` is `full`, which the `computer` tool needs."""
        return self.host.setting(PERMISSIONS_SETTING) == 'full'

    def _needs_full(self) -> str:
        return '' if self.full_access() else ' The computer tool works only under /permissions full.'

    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name='workspace',
                description=(
                    f'Run a new conversation in a sandbox ({", ".join(PROVIDERS)}; local ones run a VM on this '
                    "machine), wrap this folder's commands in bubblewrap on Linux, or show where it runs"
                ),
                handler=self.command,
                complete=self.complete,
                during_turn=True,
            ),
            # The old name, kept working for existing habits.
            Command(
                name='sandbox',
                description='Deprecated: use /workspace',
                handler=self.command,
                complete=self.complete,
                during_turn=True,
            ),
            self._computer_use_cmd,
        )

    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self._segment, self._watch_segment)

    def _segment(self) -> str:
        sandbox = self.current()
        if sandbox is None:
            return 'computer-use' if self._armed() else 'bubblewrap' if self.bubblewrap() else ''
        computer_use = self._on() and not self._watch_segment()
        return f'{sandbox.provider.name} sandbox{" (computer-use)" if computer_use else ""}'

    def _watch_segment(self) -> StatusLink | str:
        """`watch live ↗` while the desktop is on; it runs every frame, so it only reads the link minted earlier."""
        sandbox = self.current()
        if sandbox is None or sandbox.deleted or sandbox.watch_url is None or not self._on():
            return ''
        if sandbox.watch_expires is not None and monotonic() >= sandbox.watch_expires:
            return ''
        return StatusLink(text='watch live', url=sandbox.watch_url)

    async def _mint_watch_link(self, sandbox: _Sandbox) -> None:
        """Get the link `watch live` opens when the conversation shown has the desktop on and none is fresh."""
        provider = sandbox.provider
        if sandbox.deleted or not self._on() or not isinstance(provider, SupportsDesktopUrl):
            return
        if not self.full_access():
            # Getting the link starts the desktop, which only `/permissions full` lets the model use.
            return
        expires = sandbox.watch_expires
        if sandbox.watch_url is not None and (expires is None or monotonic() < expires - MINT_AHEAD):
            return
        seconds, minted = provider.desktop_link_seconds, monotonic()
        try:
            url = await provider.desktop_url(await sandbox.attach())
        except Exception as exc:  # noqa: BLE001 -- the link is extra; the command or turn goes on without it.
            # A link not yet expired keeps showing until it does.
            logger.warning('Could not get the link to watch the %s desktop: %s', provider.title, exc)
            return
        sandbox.watch_url, sandbox.watch_expires = url, None if seconds is None else minted + seconds

    def _mint_in_background(self, *, reached_only: bool = True) -> None:
        """Mint without holding up the prompt or turn; the row repaints each second, so the link shows once it arrives."""
        sandbox = self.current()
        # Only for a sandbox this session already reached, unless a turn is about to reach it: reaching one starts
        # it if it is stopped, which a conversation opened only to read must not do.
        if sandbox is None or (reached_only and sandbox.backend is None):
            return
        # One mint per sandbox: another conversation's still running must not stop this one's.
        running = self._minting.get(sandbox.ref)
        if running is None or running.done():
            self._minting[sandbox.ref] = asyncio.create_task(self._mint_watch_link(sandbox), name='pax-watch-live')

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(source=_SandboxSettingsSource(self.host))

    async def on_turn_start(self, event: TurnStart) -> None:
        del event
        await self._refresh_settings()
        await self._sync_conversation_trust()
        self._mint_in_background(reached_only=False)

    async def on_session_start(self, event: SessionStart) -> None:
        del event
        await self._sync_conversation_trust()

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        del event
        await self._sync_conversation_trust()
        self._mint_in_background()

    async def _sync_conversation_trust(self) -> None:
        """Save the trust the history recorded for the conversation's sandbox, before anything can rewind past it."""
        messages = self.host.conversation.messages
        if (ref := history_sandbox(messages)) is not None:
            try:
                await self.sync_trust(ref, *_recorded_authority(messages))
            except UserError:
                # Kept here so a rewind can't drop it; the next run saves it before it starts, or stops.
                logger.warning('Could not save the sandbox trust the history recorded', exc_info=True)

    async def sync_trust(self, ref: WorkspaceRef, *levels: Authority) -> None:
        """Lower the saved trust of the sandbox `ref` names to `levels`, and hold the sandbox to what is saved.

        Only trust a run, a `!` command or history had is saved. If `sessions.db` fails, the sandbox's runs get `'none'` until it
        answers, the sandbox stays held to `levels` for the next save, and `UserError` is raised.
        """
        if self._trust_store is None or (sandbox := self.sandbox(ref)).deleted:
            return
        level = sandbox.hold(*levels)
        try:
            saved = await self._trust_store.lower(ref, level)
        except UserError:
            sandbox.trust_unknown = True
            raise
        sandbox.trust_unknown = False
        sandbox.hold(saved)

    async def _refresh_settings(self) -> None:
        """Read the saved settings again, which another session may have changed."""
        if (database := self.host.settings_database) is not None:
            current = SandboxSettings(bubblewrap=self._bubblewrap_on, github=self._github_on)
            saved = await to_thread.run_sync(_saved_settings, database, self.host.name, current)
            self._bubblewrap_on, self._github_on = saved.bubblewrap, saved.github

    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        return render_computer_event(event)

    def sandbox(self, ref: WorkspaceRef, messages: Sequence[ModelMessage] = ()) -> _Sandbox:
        """The sandbox `ref` names, which a `/workspace` provider owns; `messages`, a history naming it, says if it has a desktop."""
        if (sandbox := self._sandboxes.get(ref)) is None:
            provider = _owner(ref)
            assert provider is not None
            sandbox = self._sandboxes[ref] = _Sandbox(provider=provider, ref=ref)
        if computer_use_state(messages) is not None:
            sandbox.add_desktop()
        return sandbox

    def current(self) -> _Sandbox | None:
        """The sandbox the conversation on screen runs in; `None` when it runs on this machine."""
        messages = self.host.conversation.messages
        ref = history_sandbox(messages)
        return None if ref is None else self.sandbox(ref, messages)

    def _on(self) -> bool:
        """Whether computer use is on in the conversation on screen."""
        return computer_use_on(self.host.conversation.messages)

    def bubblewrap(self) -> bool:
        """Whether `bubblewrap` is on: `/workspace bubblewrap` saves it without reloading the plugin."""
        return self._bubblewrap_on

    def github(self) -> bool:
        """Whether new sandboxes get GitHub access by default: `/workspace github on|off` saves it without reloading."""
        return self._github_on

    def _armed(self) -> bool:
        return self._armed_for == self.host.conversation.conversation_id

    def complete(self, args: list[str]) -> Iterable[str]:
        words = [name.split() for name in PROVIDERS]
        if len(args) <= 1:
            return (*dict.fromkeys(first for first, *_ in words), 'github', 'bubblewrap', 'delete')
        if args[0] in ('bubblewrap', 'github'):
            return ('on', 'off') if len(args) == 2 else ()
        if ' '.join(args[:-1]) in PROVIDERS:
            return ('--no-github', '--github')
        # The second word of a provider such as `local smol`.
        return [second for first, *rest in words for second in rest if first == args[0]] if len(args) == 2 else ()

    async def command(self, args: list[str]) -> str:
        match args:
            case []:
                return self._where()
            case ['delete']:
                return await self._delete()
            case ['github']:
                return await self._github_status()
            case ['github', 'on']:
                return await self._set_github(on=True)
            case ['github', 'off']:
                return await self._set_github(on=False)
            case ['bubblewrap'] | ['bubblewrap', 'on']:
                return await self._bubblewrap(on=True)
            case ['bubblewrap', 'off']:
                return await self._bubblewrap(on=False)
            case ['local']:
                return await to_thread.run_sync(partial(_local_choice, desktop=self._armed()))
            case _ if (launch := _parse_launch(args)) is not None:
                provider, github_enabled = launch
                return await self._start(provider, github_enabled=github_enabled)
            case [first, *_] if _is_directory(first):
                # `/workspace DIRECTORY` switched directories under `pax --web` before it was `/cd`.
                raise ValueError(
                    'Under pax --web, /workspace DIRECTORY is now /cd DIRECTORY; /workspace runs a conversation in a sandbox.'
                )
            case _:
                raise ValueError(
                    f'Usage: /workspace [{" | ".join(PROVIDERS)} [--no-github | --github] | '
                    'github [on | off] | bubblewrap [on | off] | delete]'
                )

    async def _toggle_computer_use(self) -> str:
        on = self._armed() if self.current() is None else self._on()
        return await self._computer_use(on=not on)

    def _where(self) -> str:
        sandbox = self.current()
        if sandbox is None:
            offer = ' or '.join(f'/workspace {name}' for name in PROVIDERS)
            parts = [f'This conversation runs on this machine. {offer} moves a new conversation into a sandbox.']
            if self.bubblewrap():
                parts.append(f'Its commands run in a bubblewrap wrapper around this folder; {BUBBLEWRAP_OFF}')
            if not self.github():
                parts.append('New sandboxes start without GitHub access; /workspace github on turns it on.')
            return ' '.join(parts)
        if sandbox.deleted:
            return f'This conversation ran in {sandbox.provider.title} sandbox {sandbox.ref.id}, now deleted. Run /new.'
        computer_use = ' with computer use on' if self._on() else ''
        github = ', without GitHub access' if _github_disabled(self.host.conversation.messages) else ''
        return (
            f'This conversation runs in {sandbox.provider.title} sandbox {sandbox.ref.id}{computer_use}{github}, '
            f'in {sandbox.provider.working_dir}. /workspace delete deletes it.'
        )

    async def _bubblewrap(self, *, on: bool) -> str:
        """Save `bubblewrap` without reloading, so open sandboxes and an armed `/computer-use` stay; the next turn follows it."""
        await self._refresh_settings()
        if on == self.bubblewrap():
            return f'Bubblewrap is already {"on" if on else "off"}.'
        if on and (missing := await to_thread.run_sync(bubblewrap_missing)) is not None:
            raise ValueError(missing)
        if self.host.plugins is None:
            raise ValueError('/workspace bubblewrap needs a Pax session.')
        self.host.save_settings(SandboxSettings(bubblewrap=on, github=self._github_on))
        self._bubblewrap_on = on
        if not on:
            return "Bubblewrap is off: from the next turn, the agent's commands run on this machine as you."
        return (
            "Bubblewrap is on: from the next turn, the agent's commands and file tools run in a bubblewrap wrapper "
            'around the folder of each conversation on this machine. They can write only inside that folder and '
            "share this machine's network. It is best effort, not a security boundary: they still run as you, "
            'and can read your files. ! lines run in it too. ' + BUBBLEWRAP_OFF
        )

    async def _github_status(self) -> str:
        await self._refresh_settings()
        if self.github():
            return (
                'GitHub access in new sandboxes is on: new sandboxes get your gh login. '
                '/workspace github off turns it off.'
            )
        return (
            'GitHub access in new sandboxes is off: new sandboxes get no token and no origin remote. '
            '/workspace github on turns it on.'
        )

    async def _set_github(self, *, on: bool) -> str:
        """Save `github` without reloading, so open sandboxes and an armed `/computer-use` stay."""
        await self._refresh_settings()
        if on == self.github():
            return f'GitHub access in new sandboxes is already {"on" if on else "off"}.'
        if self.host.plugins is None:
            raise ValueError('/workspace github needs a Pax session.')
        self.host.save_settings(SandboxSettings(bubblewrap=self._bubblewrap_on, github=on))
        self._github_on = on
        if on:
            return (
                'GitHub access in new sandboxes is on: new sandboxes get your gh login. '
                'Pass --no-github to skip it for one sandbox, or /workspace github off to turn it off.'
            )
        return (
            'GitHub access in new sandboxes is off: new sandboxes get no token and no origin remote. '
            'Pass --github to enable it for one sandbox, or /workspace github on to turn it on.'
        )

    async def _computer_use(self, *, on: bool) -> str:
        sandbox = self.current()
        if sandbox is None:
            if on and self.host.conversation.messages:
                # `/workspace PROVIDER` refuses a conversation that has run here, so arming it would promise nothing.
                raise ValueError(
                    'This conversation has already run on this machine. Run /new, then /computer-use and /workspace PROVIDER.'
                )
            self._armed_for = self.host.conversation.conversation_id if on else None
            if on:
                return (
                    'Computer use is on: /workspace PROVIDER now makes a sandbox with a desktop.' + self._needs_full()
                )
            return 'Computer use is off.'
        if sandbox.deleted:
            raise ValueError(f"This conversation's {sandbox.provider.title} sandbox was deleted. Run /new.")
        if on == self._on():
            return f'Computer use is already {"on" if on else "off"}.'
        if not on:
            await self._record_computer_use(sandbox, on=False)
            return f'Computer use is off. {sandbox.provider.title} sandbox {sandbox.ref.id} keeps running.'
        if (missing := await to_thread.run_sync(partial(sandbox.provider.missing, desktop=True))) is not None:
            raise ValueError(missing)
        if sandbox.provider.desktop_at_create and computer_use_state(self.host.conversation.messages) is None:
            # Replacing the sandbox would lose any work a fork or copy of the conversation did in it.
            raise ValueError(
                f'{sandbox.provider.title} gives a desktop only to a new sandbox. '
                f'Run /workspace delete, /new, /computer-use, then /workspace {sandbox.provider.name}.'
            )
        sandbox.add_desktop()
        await self._record_computer_use(sandbox, on=True)
        self._mint_in_background(reached_only=False)
        return 'Computer use is on: the model can see and control the desktop.' + self._needs_full()

    async def _record_computer_use(self, sandbox: _Sandbox, *, on: bool) -> None:
        """Save `/computer-use on|off` as an exchange, as `/workspace` saves its own."""
        request = SandboxCommandPart(content=f'/computer-use {"on" if on else "off"}', source=UserSource())
        messages = self.host.conversation.messages
        # The trust the sandbox is held to goes with this response too, since a `/compact` can keep it and drop every
        # response that recorded the trust.
        metadata = {
            COMPUTER_USE: on,
            SANDBOX_AUTHORITY: sandbox.hold(run_folder_authority(), *_recorded_authority(messages)),
            **({SANDBOX_GITHUB: False} if _github_disabled(messages) else {}),
        }
        response = ModelResponse(parts=[], workspace_ref=sandbox.ref, metadata=metadata)
        await self.host.conversation.commit_messages([*messages, ModelRequest(parts=[request]), response])

    def _progress(self, text: str) -> None:
        self.host.console.print(text, style=theme.color(theme.MUTED), markup=False)

    async def _start(self, provider: SandboxProvider, *, github_enabled: bool | None = None) -> str:
        current = self.current()
        if current is not None:
            if current.provider is provider:
                return f'This conversation already runs in {provider.title} sandbox {current.ref.id}.'
            raise ValueError(
                f'This conversation runs in {current.provider.title} sandbox {current.ref.id}. Run /new first.'
            )
        conversation = self.host.conversation
        if conversation.messages:
            raise ValueError(
                'This conversation has already run on this machine, and its history refers to files here. '
                f'Run /new, then /workspace {provider.name}, to start one in {provider.title}.'
            )
        desktop = self._armed()
        if (missing := await to_thread.run_sync(partial(provider.missing, desktop=desktop))) is not None:
            raise ValueError(missing)
        await self._refresh_settings()
        use_github = self._github_on if github_enabled is None else github_enabled
        github = await to_thread.run_sync(_github) if use_github else None
        checkout = await to_thread.run_sync(snapshot, self.host.directory)
        # A command runs with the editor and status row put away, so these lines are all the user sees meanwhile.
        self._progress(f'Starting the sandbox in {provider.title}...')
        ref, backend = await _create(provider, github, desktop=desktop)
        sandbox = self._sandboxes[ref] = _Sandbox(provider=provider, ref=ref, desktop=desktop, backend=backend)
        try:
            # Saved before seeding, which can take minutes, so a Pax that dies meanwhile leaves a conversation
            # naming the sandbox, which `/workspace delete` can delete. The request is Pax's, not a prompt the user
            # typed, so `/rewind` cannot cut the history back to before it. The response only names the sandbox:
            # it is empty, so providers send nothing for it, and the run's instructions say where the tools run.
            # It records the trust of the folder the sandbox copies, which is saved before anything can resume it.
            flag = '' if github_enabled is None else (' --github' if github_enabled else ' --no-github')
            request = SandboxCommandPart(content=f'/workspace {provider.name}{flag}', source=UserSource())
            metadata = {
                SANDBOX_AUTHORITY: sandbox.hold(run_folder_authority()),
                **({COMPUTER_USE: True} if desktop else {}),
                **({} if use_github else {SANDBOX_GITHUB: False}),
            }
            response = ModelResponse(parts=[], workspace_ref=ref, metadata=metadata)
            await conversation.commit_messages([ModelRequest(parts=[request]), response])
            await self._sync_conversation_trust()
            if github is not None and provider.token_in_sandbox:
                # After the commit, so a sandbox holding the token is named for `/workspace delete` even if this fails.
                await give_github_login(backend, github)
            self._progress('Copying your checkout into it...')
            # Without a login the sandbox cannot clone from GitHub, so the whole history goes over in the bundle.
            await seed(backend, checkout if github is not None else replace(checkout, clone_url=None))
        except BaseException:
            del self._sandboxes[ref]
            with anyio.CancelScope(shield=True):
                try:
                    await provider.delete(ref)
                    # Only once it is gone: a sandbox whose delete failed stays named, so `/workspace delete` retries.
                    await conversation.commit_messages([])
                finally:
                    await provider.close(backend)
            raise
        self._armed_for = None
        self._mint_in_background()
        return _started(
            provider,
            ref,
            checkout,
            github=github,
            github_disabled=not use_github,
            github_flag=github_enabled is True and not self._github_on,
            desktop=desktop,
            needs_full=self._needs_full(),
        )

    async def _delete(self) -> str:
        sandbox = self.current()
        if sandbox is None:
            return 'This conversation has no sandbox.'
        await sandbox.provider.delete(sandbox.ref)
        if (minting := self._minting.pop(sandbox.ref, None)) is not None:
            minting.cancel()
            await asyncio.wait([minting])
        # Marked first, so nothing reopens it while it closes.
        sandbox.deleted = True
        sandbox.env.clear()
        await sandbox.close()
        if self._trust_store is not None:
            try:
                await self._trust_store.forget(sandbox.ref)
            except UserError:
                logger.warning("Could not delete the deleted sandbox's saved trust", exc_info=True)
        return f'Deleted {sandbox.provider.title} sandbox {sandbox.ref.id}. Run /new to start another conversation.'

    async def on_session_end(self, event: SessionEnd) -> None:
        if self._minting:
            for task in self._minting.values():
                task.cancel()
            await asyncio.wait(self._minting.values())
        # Only closed: a sandbox is deleted only when the user says so, as its conversation can be resumed.
        for sandbox in list(self._sandboxes.values()):
            with anyio.CancelScope(shield=True):
                await sandbox.close()


BUBBLEWRAP_OFF = '/workspace bubblewrap off turns it off.'


_GITHUB_ROW = toggle_row(
    'github',
    label='GitHub access',
    description=SandboxSettings.model_fields['github'].description or '',
    labels=('on', 'off'),
)
_BUBBLEWRAP_ROW = FieldRow(
    key='bubblewrap',
    label='Bubblewrap',
    description=SandboxSettings.model_fields['bubblewrap'].description or '',
    default='false',
    choices=('true', 'false'),
    choice_labels={'true': 'on', 'false': 'off'},
    allow_custom=False,
)


class _SandboxSettingsSource(ModelFieldSource[SandboxSettings]):
    """`workspace` settings in `/plugins configure workspace`; reads `settings.db` and refuses unavailable `bubblewrap`."""

    def __init__(self, host: PluginHost[None]) -> None:
        super().__init__(host, SandboxSettings, title='Workspace settings', rows=(_GITHUB_ROW, _BUBBLEWRAP_ROW))
        self._plugin_host = host

    @property
    def settings(self) -> SandboxSettings:
        """The latest saved settings, including `/workspace` toggles from other live sessions."""
        current = super().settings
        if (database := self._plugin_host.settings_database) is None:
            return current
        return _saved_settings(database, self._plugin_host.name, current)

    def problem(self, row: FieldRow, text: str) -> str | None:
        if (problem := super().problem(row, text)) is not None:
            return problem
        if row.key == 'bubblewrap' and self.parse(row, text) is True:
            return bubblewrap_missing()
        return None


def _parse_launch(args: list[str]) -> tuple[SandboxProvider, bool | None] | None:
    """Parse `PROVIDER [--no-github | --github]` (or flag before `PROVIDER`); `None` if not a launch."""
    github: bool | None = None
    if args[-1] in ('--github', '--no-github'):
        github = args[-1] == '--github'
        words = args[:-1]
    elif args[0] in ('--github', '--no-github'):
        github = args[0] == '--github'
        words = args[1:]
    else:
        words = args
    provider = PROVIDERS.get(' '.join(words))
    return None if provider is None else (provider, github)


def _is_directory(word: str) -> bool:
    """Whether `word` reads as a directory, as `/cd` takes it, not a provider: absolute, `~`, or a drive."""
    return word.startswith(('/', '\\', '~')) or word[1:2] == ':'


def _saved_settings(database: Path, name: str, current: SandboxSettings) -> SandboxSettings:
    """The saved settings, validated as at load; `current` while the saved settings are invalid."""
    store = SettingsStore(database)
    saved = next((plugin for plugin in store.plugins() if plugin.id == name), None)
    if saved is None:
        return SandboxSettings()
    requirements = stored_requirements(store.plugin_requirements(name), saved.settings)
    applied = apply_requirements(saved.settings, requirements, defaults={}).settings
    try:
        return SandboxSettings.model_validate(applied)
    except ValidationError:
        return current


_SET_BY_PAX = frozenset({'GH_TOKEN', *SANDBOX_ENV})
"""What `request_env` refuses: `GH_TOKEN` is Pax's GitHub login (a proxy's stand-in, or unset so the saved token is used)."""


async def _in_sandbox(ctx: RunContext[None], tool: ToolDefinition) -> ToolDefinition | None:
    """`request_env` only for a run in a `/workspace` sandbox: on this machine, commands read the user's own environment."""
    return tool if _owned(ctx.workspace.ref) is not None else None


async def _create(
    provider: SandboxProvider, github: GitHubCredential | None, *, desktop: bool
) -> tuple[WorkspaceRef, SandboxBackend]:
    """`provider.create`, seen through even when `/workspace` is cancelled meanwhile, so the sandbox is not lost.

    A provider may go on creating after its caller is cancelled, as E2B's backend does, so the call is shielded and
    the cancellation is raised only once it has finished and its sandbox is deleted.
    """
    created = None
    with anyio.CancelScope(shield=True):
        created = await provider.create(github=github, desktop=desktop)
    assert created is not None  # A shielded scope is never cancelled, so the call above finished.
    ref, backend = created
    try:
        # Raises a cancellation that arrived while creating.
        await anyio.lowlevel.checkpoint()
    except BaseException:
        with anyio.CancelScope(shield=True):
            try:
                await provider.delete(ref)
            finally:
                await provider.close(backend)
        raise
    return ref, backend


def _github() -> GitHubCredential | None:
    """`gh`'s working login on github.com; `None` without `gh`, without a login, or when GitHub refuses it.

    `UserError` when GitHub does not answer in time.
    """
    try:
        token = gh_token('github.com')
    except UserError:
        return None
    # Not caught: `gh_user` asks GitHub, and a GitHub too slow to answer is no reason to say the user has no login.
    login = gh_user('github.com') if token is not None else None
    return None if token is None or login is None else GitHubCredential(login=login, token=token)


def _local_choice(*, desktop: bool) -> str:
    """What `/workspace local` says: which engine to run the VM with, and what each still needs here."""
    local = [provider for name, provider in PROVIDERS.items() if name.startswith('local ')]
    offer = ' or '.join(f'/workspace {provider.name} ({provider.title})' for provider in local)
    lines = [f'/workspace local runs a new conversation in a VM on this machine. Pick its engine: {offer}.']
    lines += [
        f'{provider.title}: {missing}'
        for provider in local
        if (missing := provider.missing(desktop=desktop)) is not None
    ]
    return '\n'.join(lines)


def _started(
    provider: SandboxProvider,
    ref: WorkspaceRef,
    checkout: Snapshot,
    *,
    github: GitHubCredential | None,
    github_disabled: bool,
    github_flag: bool,
    desktop: bool,
    needs_full: str,
) -> str:
    """What `/workspace PROVIDER` says once the sandbox holds the checkout; `needs_full` follows the desktop line."""
    if checkout.head is None and checkout.work is None:
        holds = 'an empty folder: this folder is not in a Git repository with files'
    else:
        at = f'{checkout.branch} at {checkout.head[:7]}' if checkout.branch and checkout.head else 'this checkout'
        holds = f'{at}{", with your uncommitted changes" if checkout.changed else ""}'
    lines = [f'This conversation now runs in {provider.title} sandbox {ref.id}. {provider.working_dir} holds {holds}.']
    if desktop:
        lines.append('Computer use is on: the model can see and control its desktop.' + needs_full)
    if github_disabled:
        lines.append(
            'GitHub access is off for this sandbox: no token was sent, and the copy has no origin remote. '
            f'To start one with GitHub access, run /workspace delete, /new, and /workspace {provider.name} --github.'
        )
        lines.append('Your files here stay as they are. ! commands run in the sandbox too.')
        return '\n'.join(lines)
    if github is None:
        rerun = f'/workspace {provider.name} --github' if github_flag else f'/workspace {provider.name}'
        lines.append(
            'gh has no GitHub login here, so the sandbox cannot push or reach private repositories. '
            f'Run /workspace delete and gh auth login, then /new and {rerun} again.'
        )
    else:
        lines.append(
            f'git and gh there act as @{github.login}, on every repository that login reaches. '
            + (
                'The token is saved in the sandbox, where anything run there can read it, until the sandbox is deleted.'
                if provider.token_in_sandbox
                else f"{provider.title}'s proxy, outside the sandbox, holds the token until the sandbox is deleted."
            )
        )
        if checkout.clone_url is None and checkout.head is not None:
            lines.append('origin is not on GitHub, so pushing it needs credentials the sandbox does not have.')
    lines.append(
        'Your files here stay as they are: ask the agent to push, then pull here. ! commands run in the sandbox too.'
    )
    return '\n'.join(lines)
