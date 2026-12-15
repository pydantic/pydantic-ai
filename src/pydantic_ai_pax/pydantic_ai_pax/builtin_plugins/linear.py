"""Use Linear, with its key kept in /keys.

The built-in `linear` plugin: harness `Linear`, set up in a settings menu, with its key named in `/keys`.

The settings menu (`/plugins configure linear`, also opened on `/plugins add`, `/plugins enable`, Space or `c` in
`/plugins`, and the web UI's plugins panel) edits every setting harness `Linear` takes from a user: how to sign in,
which `/keys` entry to use, read-only access, and whether to pass the server's instructions. Edits are saved as they
are made. Plugin settings are plaintext SQLite, so they carry no credential: the menu's key row picks a saved key or
saves a new one under `LINEAR_API_KEY`, and only that name is stored. Each run resolves the name, so replacing the
key in `/keys` reaches Linear on the next run and a deleted key fails the run instead of connecting without it.

The browser sign-in runs only from that menu or `/linear login`, never while loading or in a prompt; see
`pydantic_ai_pax.plugins.sign_in`. Its tokens are kept in the keyring under `mcp-plugin_linear`.
"""

from collections.abc import Sequence
from functools import partial
from typing import Generic, Literal

from anyio import to_thread
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.linear import Linear
from pydantic_ai_pax.builtin_plugins.integration_auth import AUTH_FEATURE, older_auth
from pydantic_ai_pax.builtin_plugins.key_slot import builtin_key_slot
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.api_keys import KeyReference, SavedKey, load_keys
from pydantic_ai_pax.mcp import OAuthSignIn
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, Option, SettingsMenu
from pydantic_ai_pax.plugins.sign_in import (
    is_signed_in,
    sign_in_command,
    sign_in_now,
    warn_if_signed_out,
)

KEY_NAME = 'LINEAR_API_KEY'
"""The `/keys` label a new Linear key is saved under, and the one used until the menu picks another."""
ACCOUNT = 'linear'
"""Credential-store account holding the chosen key's name. `api_keys.key_users` checks it before a rename."""
TOKEN_ACCOUNT = 'plugin_linear'
"""`TokenStore` name for OAuth tokens. `/mcp` server names cannot contain `_`, so no `/mcp` server shares it."""
# The endpoints harness `Linear` connects to; with `client`, the plugin picks the URL itself.
_URL = 'https://mcp.linear.app/mcp'
_READ_ONLY_URL = 'https://mcp.linear.app/mcp/readonly'
_RECONFIGURE = '/plugins configure linear'


def sign_in(read_only: bool) -> OAuthSignIn:
    """The browser sign-in for the endpoint `read_only` picks: the URL carries `read_only`.

    `Linear`'s own `read_only` with a `client` filters on tool annotations instead, which would be a second,
    different boundary.
    """
    url = _READ_ONLY_URL if read_only else _URL
    return OAuthSignIn(
        name=TOKEN_ACCOUNT, renamed_from='linear_plugin', service='Linear', setup='/linear login', url=url
    )


class LinearSettings(BaseModel):
    """The JSON a `linear` declaration may carry. Credentials live in `/keys` or the keyring, never here.

    These are the harness `Linear` fields a user chooses. Linear's hosted server has one URL (plus its read-only
    variant) and takes the workspace from the signed-in account, so there is no base URL or workspace field.
    """

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    auth: Literal['browser', 'key'] = Field(
        default='key', description='An API key from /keys, or browser sign-in with tokens kept in the keyring.'
    )
    read_only: bool = Field(default=True, description="Connect to Linear's read-only endpoint.")
    include_instructions: bool = Field(default=True, description="Pass the server's own instructions to the agent.")

    @model_validator(mode='before')
    @classmethod
    def _older_auth(cls, data: object) -> object:
        return older_auth(data, values={'api_key': 'key', 'oauth': 'browser'})


_KEY_SLOT = builtin_key_slot(
    ACCOUNT, default_name=KEY_NAME, service='Linear', setup=f'Choose again with {_RECONFIGURE}.'
)


class LinearPlugin(Plugin[LinearSettings, DepsT]):
    """`Linear` and its settings menu; a missing key is reported on load and fails each run until one is chosen."""

    requires = {'auth': [AUTH_FEATURE]}

    def __init__(self, host: PluginHost[DepsT], settings: LinearSettings) -> None:
        super().__init__(host, settings)
        self._oauth_for_run = sign_in(settings.read_only).for_run(
            lambda client: Linear[DepsT](
                defer_loading=True, client=client, include_instructions=self.settings.include_instructions
            )
        )

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        if settings.auth == 'browser':
            return (self.for_run,)

        def token(ctx: RunContext[DepsT]) -> str:
            return saved_key()(ctx)

        return (
            Linear[DepsT](
                defer_loading=True,
                auth=token,
                read_only=settings.read_only,
                include_instructions=settings.include_instructions,
            ),
        )

    def get_commands(self) -> Sequence[Command]:
        settings = self.settings
        if settings.auth == 'browser':
            return (sign_in_command('linear', sign_in(settings.read_only)),)
        return (
            Command.subcommands(
                'linear',
                f'Show which /keys entry Linear uses (/linear status); sign-in and key: {_RECONFIGURE}.',
                {'status': lambda: to_thread.run_sync(_key_status, abandon_on_cancel=True)},
                default='status',
                during_turn=True,
            ),
        )

    async def for_run(self, ctx: RunContext[DepsT]) -> Linear[DepsT] | None:
        """The browser sign-in's `Linear`, or nothing until one is stored. Checked per run, so no reload is needed."""
        return await self._oauth_for_run(ctx)

    def settings_menu(self) -> SettingsMenu:
        source = _Settings(self.host)
        return SettingsMenu(
            source=source,
            actions={
                'auth': partial(source.choose, key='auth'),
                'api_key': pick_key,
                'read_only': partial(source.choose, key='read_only'),
            },
        )

    async def on_session_start(self, event: SessionStart) -> None:
        if self.settings.auth == 'browser':
            await warn_if_signed_out(sign_in(self.settings.read_only), self.host.console)
            return
        try:
            await to_thread.run_sync(lambda: saved_key()(None))
        except UserError as exc:
            self.host.warn(f'Linear: {exc}')


class _Settings(ModelFieldSource[LinearSettings], Generic[DepsT]):
    """The rows of the Linear settings menu; a `plugins.menus.FieldSource`."""

    title = 'Linear settings'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        super().__init__(host, LinearSettings, title=self.title)

    def rows(self) -> list[FieldRow]:
        rows = [
            FieldRow(
                key='auth',
                label='Sign-in',
                description=LinearSettings.model_fields['auth'].description or '',
                default='key',
                choices=('key', 'browser'),
                choice_labels={'key': 'API key from /keys', 'browser': 'Browser sign-in (OAuth)'},
                allow_custom=False,
            )
        ]
        if self.settings.auth == 'key':
            rows.append(
                FieldRow(
                    key='api_key',
                    label='API key',
                    description=(
                        'Enter picks a saved /keys entry or enters a new key, masked. Only the name is stored; '
                        f'R goes back to {KEY_NAME}. Several plugins can share one entry.'
                    ),
                    default=KEY_NAME,
                    note=self._key_note(),
                )
            )
        rows += [
            FieldRow(
                key='read_only',
                label='Access',
                description=LinearSettings.model_fields['read_only'].description or '',
                default='true',
                choices=('true', 'false'),
                choice_labels={'true': 'Read-only', 'false': 'Read and write'},
                allow_custom=False,
            ),
            FieldRow(
                key='include_instructions',
                label='Server instructions',
                description=LinearSettings.model_fields['include_instructions'].description or '',
                default='true',
                choices=('true', 'false'),
                choice_labels={'true': 'Include', 'false': 'Leave out'},
                allow_custom=False,
            ),
        ]
        return rows

    def current(self, row: FieldRow) -> str:
        if row.key == 'api_key':
            try:
                return reference().name
            except UserError:
                return '(invalid choice)'
        return super().current(row)

    def apply(self, row: FieldRow, raw: str) -> str:
        self.save(self.updated(row, raw))
        return f'Linear {row.label}: {row.display(raw)}.'

    def reset(self, row: FieldRow) -> str:
        if row.key == 'api_key':
            _KEY_SLOT.clear()
            return f'Linear uses {KEY_NAME} from /keys from the next run.'
        self.save(self.updated(row, row.default))
        return f'Linear {row.label}: {row.display(row.default)} (default).'

    async def choose(self, dialogs: Dialogs, *, key: str) -> list[str]:
        """Pick the Sign-in or Access row's value, then sign in when browser sign-in has none for its endpoint.

        Both rows are actions, not plain choices, because the endpoint, and so the sign-in, follows both.
        """
        [row] = [row for row in await to_thread.run_sync(self.rows) if row.key == key]
        picked = await dialogs.choose(
            title=f'Choose {row.label}',
            options=[Option(value=choice, label=row.display(choice)) for choice in row.choices],
            current=await to_thread.run_sync(self.current, row),
            description=row.description,
        )
        if picked is None:
            return []
        messages = [await to_thread.run_sync(self.apply, row, picked)]
        settings = await to_thread.run_sync(lambda: self.settings)
        if settings.auth == 'browser':
            method = sign_in(settings.read_only)
            if not await is_signed_in(method):
                messages.append(await sign_in_now(method, dialogs))
        return messages

    def _key_note(self) -> str:
        try:
            name = reference().name
        except UserError as exc:
            return str(exc)
        return '' if name in load_keys() else f'{name} is missing from /keys'


def reference() -> KeyReference:
    """The key Linear uses: the one chosen in the settings menu, else `LINEAR_API_KEY`."""
    return _KEY_SLOT.load() or KeyReference(name=KEY_NAME)


def _key_status() -> str:
    key = saved_key()
    try:
        key(None)
    except UserError as exc:
        return str(exc)
    return f'Linear uses {key.name} from /keys.'


def saved_key() -> SavedKey:
    """The chosen key, read again on each call so a new choice in the menu reaches the next run."""
    return SavedKey(name=reference().name, setup=f'Restore it in /keys or reconfigure through {_RECONFIGURE}.')


async def pick_key(dialogs: Dialogs) -> list[str]:
    """Pick a `/keys` entry or enter a new key masked; save the name, and the value only in `/keys`."""
    try:
        key = await _KEY_SLOT.choose(dialogs, label='Linear API key')
    except UserError as exc:  # Deleted from `/keys` since it was picked.
        return [str(exc)]
    if key is None:
        return ['Linear key unchanged.']
    return [f'Linear uses {key.name} from /keys from the next run.']
