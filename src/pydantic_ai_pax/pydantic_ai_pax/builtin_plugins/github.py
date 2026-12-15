"""Work with GitHub through GitHub's hosted MCP tools.

The built-in `github` plugin: GitHub's hosted MCP tools, through harness `GitHub`.

The token comes from the GitHub CLI's browser sign-in, or from `/keys`. The plugin's settings hold only
which one (and a key's name) plus the non-secret `GitHub` options, all edited in the settings menu that
`GitHubPlugin.settings_menu` declares, so it opens with `/plugins configure github` and in the web UI's
plugins panel.
"""

import re
import threading
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Generic, Literal
from urllib.parse import urlsplit

import anyio
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.github import GITHUB_MCP_URL, GitHub
from pydantic_ai_pax.builtin_plugins.integration_auth import AUTH_FEATURE, older_auth
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.api_keys import KeyReference, SavedKey, load_keys
from pydantic_ai_pax.gh_cli import GhLogin, GhToken, gh_host, gh_token, start_login
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.keys import choose_key
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, Option, SettingsMenu
from pydantic_ai_pax.ui.browser import open_browser

KEY_NAME = 'GITHUB_TOKEN'
"""The conventional `/keys` label, shared by every plugin that uses a GitHub token. Not read from the environment."""
SETUP = 'Run /plugins configure github to sign in or choose a token.'
ENTERPRISE = 'enterprise'
"""The host choice that asks for a GitHub Enterprise Cloud URL."""
OPEN_BROWSER: Callable[[str], bool] = open_browser
"""Opens GitHub's device page during `gh` sign-in; tests swap it out."""
_GROUP = re.compile(r'[a-z][a-z0-9_]*')


class GitHubSettings(BaseModel):
    """The JSON a `github` declaration may carry: `GitHub`'s non-secret options and the name of its token."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    auth: Literal['gh', 'key'] = Field(
        default='gh', description="Use the GitHub CLI's browser sign-in, or the saved key named by `token`."
    )
    token: KeyReference = Field(
        default_factory=lambda: KeyReference(name=KEY_NAME), description='The saved API key in /keys to connect with.'
    )
    url: str = Field(default=GITHUB_MCP_URL, description="GitHub's MCP endpoint, or a ghe.com one.")
    read_only: bool = Field(default=True, description="Offer only GitHub's read tools.")
    toolsets: list[str] | None = Field(default=None, description="GitHub's tool groups; `None` keeps its defaults.")
    include_instructions: bool = Field(default=True, description="Forward the server's instructions to the agent.")

    @model_validator(mode='before')
    @classmethod
    def _older_auth(cls, data: object) -> object:
        """Earlier builds saved the choice as `login`."""
        return older_auth(data, field='login', values={})

    @model_serializer(mode='wrap')
    def _older_builds_read_login(self, handler: SerializerFunctionWrapHandler) -> dict[str, JsonValue]:
        """Also save the choice as `login`: older builds drop the tagged `auth` and read it there instead."""
        return {**handler(self), 'login': self.auth}

    @field_validator('url')
    @classmethod
    def _https(cls, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme != 'https' or not parts.hostname:
            raise ValueError('Use an https:// URL.')
        return url

    @field_validator('toolsets')
    @classmethod
    def _groups(cls, groups: list[str] | None) -> list[str] | None:
        if groups is not None and not groups:
            raise ValueError('Name at least one tool group, or use the server defaults.')
        if groups is not None and not all(_GROUP.fullmatch(group) for group in groups):
            raise ValueError('Tool groups are lowercase names such as repos, separated by commas.')
        return groups


class GitHubPlugin(Plugin[GitHubSettings, DepsT]):
    """`GitHub` with a token resolved from `gh` or `/keys` on every run, and a settings menu."""

    requires = {'auth': [AUTH_FEATURE]}

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        auth = (
            GhToken(hostname=gh_host(settings.url), setup=SETUP)
            if settings.auth == 'gh'
            else SavedKey(name=settings.token.name, setup=SETUP)
        )
        return (
            GitHub[DepsT](
                defer_loading=True,
                auth=auth,
                url=settings.url,
                read_only=settings.read_only,
                toolsets=settings.toolsets,
                include_instructions=settings.include_instructions,
            ),
        )

    def get_commands(self) -> Sequence[Command]:
        return (
            Command.subcommands(
                'github',
                'Show where GitHub gets its token (/github status); settings: /plugins configure github.',
                {'status': self._status},
                default='status',
                during_turn=True,
            ),
        )

    async def _status(self) -> str:
        settings = self.current_settings()
        problem = await anyio.to_thread.run_sync(_token_problem, settings, abandon_on_cancel=True)
        if problem is not None:
            return f'GitHub has no token: {problem} {SETUP}'
        if settings.auth == 'key':
            return f'GitHub uses {settings.token.name} from /keys.'
        return f'GitHub uses the GitHub CLI login for {gh_host(settings.url)}.'

    def settings_menu(self) -> SettingsMenu:
        source = GitHubSource(self.host)
        return SettingsMenu(
            source=source,
            actions={
                'auth': lambda dialogs: _pick_login(source, dialogs),
                'url': lambda dialogs: _pick_host(source, dialogs),
            },
        )

    async def on_session_start(self, event: SessionStart) -> None:
        # Loading anyway keeps the settings menu available; each run fails closed until there is a token.
        # A worker thread, because `gh` and the `/keys` lock can take a while.
        problem = await anyio.to_thread.run_sync(_token_problem, self.settings, abandon_on_cancel=True)
        if problem is not None:
            self.host.warn(f'GitHub has no token: {problem} {SETUP}')


def _token_problem(settings: GitHubSettings) -> str | None:
    """Why no token is available now, or `None` when there is one."""
    if settings.auth == 'key':
        return None if settings.token.name in load_keys() else f'{settings.token.name} is not in /keys.'
    hostname = gh_host(settings.url)
    try:
        token = gh_token(hostname)
    except UserError as exc:
        return str(exc)
    return None if token else f'the GitHub CLI is not signed in to {hostname}.'


def enterprise_url(text: str) -> str:
    """The MCP endpoint for a ghe.com host such as `octocorp.ghe.com`; any other URL is kept as typed."""
    text = text.strip()
    parts = urlsplit(text if '://' in text else f'https://{text}')
    host = parts.hostname or ''
    if host.endswith('.ghe.com') and not host.startswith('copilot-api.'):
        return f'https://copilot-api.{host}/mcp'
    if host.startswith('copilot-api.') and parts.path in ('', '/'):
        return f'https://{host}/mcp'
    return parts.geturl()


_LOGIN = FieldRow(
    key='auth',
    label='Sign-in',
    description=(
        'Sign in through the GitHub CLI in your browser (gh keeps the token in your OS keyring), or use a '
        'token saved in /keys. Plugin settings never hold the token itself.'
    ),
    default='gh',
    choices=('gh', 'key'),
    choice_labels={'gh': 'GitHub CLI (browser)', 'key': 'Token saved in /keys'},
    allow_custom=False,
)
_HOST = FieldRow(
    key='url',
    label='GitHub host',
    description='github.com, or GitHub Enterprise Cloud with data residency (ghe.com). Enterprise Server has no hosted MCP.',
    default=GITHUB_MCP_URL,
    choices=(GITHUB_MCP_URL, ENTERPRISE),
    choice_labels={GITHUB_MCP_URL: 'github.com', ENTERPRISE: 'GitHub Enterprise Cloud (ghe.com)'},
    allow_custom=False,
)
_ENTERPRISE_URL = FieldRow(
    key='enterprise_url',
    label='Enterprise URL',
    description='Your ghe.com host, such as octocorp.ghe.com, or the full MCP URL.',
    default=GITHUB_MCP_URL,
)
_ROWS = (
    _LOGIN,
    _HOST,
    FieldRow(
        key='read_only',
        label='Tools',
        description='Read-only keeps the agent from changing repositories, issues, or pull requests.',
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'read-only', 'false': 'read and write'},
        allow_custom=False,
    ),
    FieldRow(
        key='toolsets',
        label='Tool groups',
        description=(
            'Comma-separated GitHub tool groups, such as repos, issues, pull_requests, actions, code_security, '
            'discussions, gists, notifications, orgs, projects, or users.'
        ),
        default='default',
        choices=('default', 'all', 'repos,issues,pull_requests', 'context,repos,issues,pull_requests,users'),
        choice_labels={'default': 'server defaults', 'all': 'every group'},
    ),
    FieldRow(
        key='include_instructions',
        label='Server instructions',
        description="Whether the GitHub server's own instructions reach the agent.",
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'forwarded', 'false': 'left out'},
        allow_custom=False,
    ),
)


class GitHubSource(ModelFieldSource[GitHubSettings], Generic[DepsT]):
    """The settings menu's rows, read from and saved straight to the plugin's settings."""

    title = 'GitHub'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        """Every edit goes through `host.save_settings`."""
        super().__init__(host, GitHubSettings, title=self.title)
        self._checked: tuple[GitHubSettings, str | None] | None = None

    def rows(self) -> list[FieldRow]:
        """Every option, with sign-in marked when no token is available, checked again only after a save."""
        settings = self.settings
        if self._checked is None or self._checked[0] != settings:
            self._checked = (settings, _token_problem(settings))
        return [replace(_LOGIN, note='no token') if self._checked[1] else _LOGIN, *_ROWS[1:]]

    def current(self, row: FieldRow) -> str:
        """The value as the user would type it."""
        settings = self.settings
        if row.key == 'auth' and settings.auth == 'key':
            return f'{settings.token.name} in /keys'
        if row.key == 'toolsets':
            return ','.join(settings.toolsets) if settings.toolsets else 'default'
        return super().current(row)

    def parse(self, row: FieldRow, raw: str) -> JsonValue:
        if row.key == 'toolsets':
            return None if raw == 'default' else [group.strip() for group in raw.split(',')]
        return super().parse(row, raw)

    def updated(self, row: FieldRow, raw: str) -> GitHubSettings:
        if row.key == 'enterprise_url':
            return super().updated(_HOST, enterprise_url(raw))
        return super().updated(row, raw)

    def save(self, settings: GitHubSettings) -> None:
        self._checked = None
        super().save(settings)


def _options(row: FieldRow) -> list[Option]:
    return [Option(value=choice, label=row.display(choice)) for choice in row.choices]


async def _pick_login(source: GitHubSource[DepsT], dialogs: Dialogs) -> list[str]:
    """Pick where the token comes from, then sign in through `gh` or pick a key in `/keys`."""
    picked = await dialogs.choose(
        title=f'Choose {_LOGIN.label}', options=_options(_LOGIN), current=source.settings.auth
    )
    if picked is None:
        return []
    return await (_pick_token(source, dialogs) if picked == 'key' else _sign_in_with_gh(source, dialogs))


async def _pick_token(source: GitHubSource[DepsT], dialogs: Dialogs) -> list[str]:
    """Pick a saved key or save a new masked one; only its name goes into the settings."""
    name = source.settings.token.name
    reference = await choose_key(name=name, label=f'GitHub token (saved in /keys as {name})', dialogs=dialogs)
    if reference is None:
        return []
    settings = source.settings.model_copy(update={'auth': 'key', 'token': reference})
    await anyio.to_thread.run_sync(source.save, settings)
    return [f'GitHub uses the saved key {reference.name}. Manage it in /keys.']


async def _sign_in_with_gh(source: GitHubSource[DepsT], dialogs: Dialogs) -> list[str]:
    """Use `gh`'s login for the configured host, signing in through the browser when it has none."""
    hostname = gh_host(source.settings.url)
    messages: list[str] = []
    try:
        if await anyio.to_thread.run_sync(gh_token, hostname, abandon_on_cancel=True) is None:
            if not await dialogs.wait(
                title='Signing in to GitHub',
                description=(
                    'Approve the one-time code in your browser; gh copied it to your clipboard.\n\n'
                    'This closes by itself once gh finishes. Esc cancels and stops gh.'
                ),
                task=lambda show: _gh_login(hostname, show, messages),
            ):
                return []
            if await anyio.to_thread.run_sync(gh_token, hostname, abandon_on_cancel=True) is None:
                return messages
    except UserError as exc:
        return [*messages, str(exc)]
    await anyio.to_thread.run_sync(source.save, source.settings.model_copy(update={'auth': 'gh'}))
    return [*messages, f'GitHub uses your GitHub CLI login for {hostname}.']


async def _gh_login(hostname: str, show: Callable[[str], None], messages: list[str]) -> None:
    """Run `gh auth login --web`, showing its code and opening the page; add how it ended to `messages`.

    Cancelling stops `gh`, whether it is still starting or waiting for the browser.
    """
    stop = threading.Event()
    started: list[GhLogin] = []

    def start() -> GhLogin | str | None:
        login = start_login(hostname, stopping=stop.is_set)
        if isinstance(login, GhLogin):
            started.append(login)
            if stop.is_set():  # Cancelled just as the code arrived: `finally` below may have missed it.
                login.cancel()
        return login

    try:
        login = await anyio.to_thread.run_sync(start, abandon_on_cancel=True)
        if isinstance(login, str):
            messages.append(login)
        if not isinstance(login, GhLogin):
            return  # A failure, or `None` once stopped, which nothing awaits by then.
        show(f'Enter {login.code} at {login.url}')
        await anyio.to_thread.run_sync(_open, login.url, abandon_on_cancel=True)
        messages.append(await anyio.to_thread.run_sync(login.finish, abandon_on_cancel=True))
    finally:
        stop.set()
        with anyio.CancelScope(shield=True):
            for login in started:
                if login.process.poll() is None:
                    await anyio.to_thread.run_sync(login.cancel)


def _open(url: str) -> None:
    try:
        OPEN_BROWSER(url)
    except webbrowser.Error:
        pass  # The URL is on screen.


async def _pick_host(source: GitHubSource[DepsT], dialogs: Dialogs) -> list[str]:
    """github.com, or a GitHub Enterprise Cloud host typed and checked like any other edit."""
    url = source.settings.url
    picked = await dialogs.choose(
        title=f'Choose {_HOST.label}',
        options=_options(_HOST),
        current=GITHUB_MCP_URL if url == GITHUB_MCP_URL else ENTERPRISE,
    )
    if picked is None:
        return []
    if picked != ENTERPRISE:
        return [await anyio.to_thread.run_sync(source.apply, _HOST, GITHUB_MCP_URL)]
    typed = await dialogs.text(
        title=f'New value for {_ENTERPRISE_URL.label}',
        placeholder=f'current: {url}',
        check=lambda text: source.problem(_ENTERPRISE_URL, text),
        description=_ENTERPRISE_URL.description,
    )
    if not typed:
        return []
    return [await anyio.to_thread.run_sync(source.apply, _ENTERPRISE_URL, typed)]
