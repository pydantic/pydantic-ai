"""Use Grain meeting recordings, with its token kept in /keys.

The built-in `grain` plugin: harness's `Grain` capability, with no secret in plugin settings.

`/plugins configure grain` (or `c` in `/plugins`, and turning the plugin on) opens a menu for the token source and the non-secret settings,
also shown in the web UI's plugins panel; each change is saved at once and applies to the next prompt. The token comes from, in order: the `GRAIN_ACCESS_TOKEN` environment variable; a named key from
`/keys` (only the key's name is saved, and it is resolved on every run, so replacing the key in `/keys` applies and
deleting it fails closed); or a browser sign-in whose tokens go to the OS keyring the way `/mcp` OAuth servers keep
theirs. The browser sign-in runs only from `/grain login` or choosing it in the menu, never while loading or in a
prompt; see `pydantic_ai_pax.plugins.sign_in`. Until it is done, Grain adds no tools.
"""

import os
from collections.abc import Hashable, Sequence
from functools import partial

from anyio import to_thread
from pydantic import BaseModel, ConfigDict

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai_harness.grain import Grain
from pydantic_ai_pax.builtin_plugins.key_slot import builtin_key_slot
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.api_keys import KeyReference, resolve_key
from pydantic_ai_pax.mcp import OAuthSignIn
from pydantic_ai_pax.plugins import Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, Option, SettingsMenu
from pydantic_ai_pax.plugins.sign_in import (
    is_signed_in,
    sign_in_now,
    sign_in_subcommands,
    sign_out_now,
    status as sign_in_status,
    warn_if_signed_out,
)
from pydantic_ai_pax.ui.menus import dialogs as terminal

GRAIN_MCP_URL = 'https://api.grain.com/_/mcp'
"""Grain's hosted MCP endpoint, the one `Grain` connects to when it is given a token rather than a client."""

TOKEN_ACCOUNT = 'plugin_grain'
"""The `TokenStore` name. `/mcp` server names cannot contain `_`, so no `/mcp` server shares these tokens."""

KEY_NAME = 'GRAIN_ACCESS_TOKEN'
"""The environment variable harness's `Grain` reads, and the `/keys` label a token typed into `/grain key` gets."""

KEY_ACCOUNT = 'grain'
"""The credential-store account holding the name of the chosen `/keys` entry, never the token."""


_KEY_SLOT = builtin_key_slot(
    KEY_ACCOUNT, default_name=KEY_NAME, service='Grain', setup='Choose a key again with /grain key.'
)


class KeyChoice(BaseModel):
    """Kept for backwards compatibility; Grain now stores key references through `KeySlot`."""

    token: KeyReference


def saved_key() -> KeyReference | None:
    """The `/keys` entry chosen with `/grain key`, or `None` when there is none."""
    return _KEY_SLOT.load()


class GrainSettings(BaseModel):
    """Plugin settings, edited in the Grain settings menu. They are plaintext, so they hold no token.

    Grain's MCP endpoint is fixed and has no workspace or base URL option, so these are all the knobs `Grain` has.
    """

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True, hide_input_in_errors=True)
    read_only: bool = True
    """Offer only the tools Grain marks read-only; `false` also lets the agent create clips and tag meetings."""
    include_instructions: bool = True
    """Pass Grain's own server instructions to the agent."""


SIGN_IN = OAuthSignIn(
    name=TOKEN_ACCOUNT,
    service='Grain',
    setup='/grain login',
    url=GRAIN_MCP_URL,
    # Grain's client registration rejects a `127.0.0.1` redirect URI with `invalid_redirect_uri`
    # and accepts `localhost` (checked 2026-09-25).
    callback_host='localhost',
)
"""The browser sign-in; its tokens are the keyring credential `mcp-plugin_grain`."""


class GrainConnection:
    """What the Grain menu and `/grain key` change mid-session: the settings, the chosen key, and the `Grain` built from them."""

    def __init__(self, host: PluginHost[None]) -> None:
        """Settings are read on use; `GrainPlugin.prepare` reads the key choice."""
        self.host = host
        self.key: KeyReference | None = None
        self._built: tuple[Hashable, Grain[None]] | None = None

    @property
    def source(self) -> OAuthSignIn | KeyReference | None:
        """Where this run's token comes from; `None` means the environment variable."""
        if os.environ.get(KEY_NAME):
            return None
        return self.key or SIGN_IN

    @property
    def settings(self) -> GrainSettings:
        """The saved settings, read each time so an edit made anywhere reaches the next prompt."""
        return self.host.settings(GrainSettings)

    def mark_configured(self) -> None:
        """Save the defaults once, which marks the plugin configured and ends the startup hint."""
        if not self.settings.model_fields_set:
            self.host.save_settings(GrainSettings.model_validate(self.settings.model_dump()))

    async def capability(self, _ctx: RunContext[None]) -> Grain[None] | None:
        """The `Grain` for this run, or nothing while the browser sign-in is not done.

        A token source's `Grain` is rebuilt only when the source or a setting changed. The browser sign-in's is
        new each run, since FastMCP keeps tokens in memory once connected and `/grain logout` must reach the next run.
        """
        source = self.source
        read_only, instructions = self.settings.read_only, self.settings.include_instructions
        if isinstance(source, OAuthSignIn):
            if not await is_signed_in(source):
                return None
            return Grain[None](
                defer_loading=True, client=source.client(), read_only=read_only, include_instructions=instructions
            )
        identity = (source.name if isinstance(source, KeyReference) else None, self.settings)
        if self._built is None or self._built[0] != identity:
            if source is None:
                built = Grain[None](defer_loading=True, read_only=read_only, include_instructions=instructions)
            else:
                built = Grain[None](
                    defer_loading=True,
                    auth=partial(_resolve, source),
                    read_only=read_only,
                    include_instructions=instructions,
                )
            self._built = (identity, built)
        return self._built[1]


class GrainPlugin(Plugin[GrainSettings]):
    """`Grain`, authenticated by `GRAIN_ACCESS_TOKEN`, a named `/keys` entry, or a browser sign-in."""

    credentials = (_KEY_SLOT, SIGN_IN)

    def __init__(self, host: PluginHost[None], settings: GrainSettings) -> None:
        super().__init__(host, settings)
        self.connection = GrainConnection(host)
        self._command = Command.subcommands(
            'grain',
            'Show how Grain connects, choose its /keys token, or sign in or out (/grain key|login|logout).',
            {
                'key': partial(_grain_key, plugin=self),
                **sign_in_subcommands(SIGN_IN),
                'logout': partial(_grain_logout, plugin=self),
                'status': partial(_grain_status, plugin=self),
            },
            default='status',
            usage='Usage: /grain [status | key | login | logout]; settings: /plugins configure grain',
            during_turn=True,
        )

    async def prepare(self) -> None:
        self.connection.key = await to_thread.run_sync(saved_key)

    @property
    def command(self) -> Command:
        """The `/grain` command registered by this plugin."""
        return self._command

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (self.connection.capability,)

    def get_commands(self) -> Sequence[Command]:
        return (self._command,)

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(
            source=GrainForm(self.connection),
            actions={TOKEN_ROW: partial(choose_token, connection=self.connection)},
            searchable=False,
        )

    async def _configure(self) -> str:
        message = await super()._configure()
        if self.host.console.is_terminal:
            # Closing the terminal menu counts as configuring it; the web UI's panel has no close to hook.
            await to_thread.run_sync(self.connection.mark_configured)
        return message

    async def on_session_start(self, event: SessionStart) -> None:
        connection = self.connection
        if connection.source is not SIGN_IN:
            return
        if not connection.settings.model_fields_set:
            self.host.info(
                'Grain uses its defaults (read-only, browser sign-in). /grain key picks a /keys token; '
                '/plugins configure grain changes settings.'
            )
        await warn_if_signed_out(SIGN_IN, self.host.console)


def _resolve(reference: KeyReference, _ctx: RunContext[None]) -> str:
    # Per run, so a key replaced in /keys applies and a deleted one fails closed.
    return resolve_key(token=reference)


async def grain_command(args: list[str], *, plugin: GrainPlugin) -> str:
    """Report the token source, choose a `/keys` token, sign in, or sign out."""
    return await plugin.command.run(args)


async def _grain_key(*, plugin: GrainPlugin) -> str:
    return '\n'.join(await choose_token(terminal.command_dialogs(), connection=plugin.connection))


async def _grain_status(*, plugin: GrainPlugin) -> str:
    source = plugin.connection.source
    if source is None:
        return f'Grain uses the {KEY_NAME} environment variable.'
    if isinstance(source, KeyReference):
        return f'Grain uses the /keys entry {source.name}.'
    return await to_thread.run_sync(sign_in_status, SIGN_IN, abandon_on_cancel=True)


async def _grain_logout(*, plugin: GrainPlugin) -> str:
    source = plugin.connection.source
    if source is None:
        return f'Grain uses {KEY_NAME}, which /grain logout cannot revoke. Unset it, then /plugins reload grain.'
    if isinstance(source, KeyReference):
        return f'Grain uses the /keys entry {source.name}. Choose "No API key" in /grain key to stop using it.'
    return await sign_out_now(SIGN_IN)


_KEY = 'key'
_NO_KEY = 'none'
_UNCHANGED = 'Grain key unchanged.'


async def choose_token(dialogs: Dialogs, *, connection: GrainConnection) -> list[str]:
    """Pick a `/keys` entry or type a token, saved to `/keys` as `GRAIN_ACCESS_TOKEN`; only the name is kept here.

    Choosing no key means the browser sign-in, which starts now unless one is stored.
    """
    source = await dialogs.choose(
        title='Grain token',
        options=[
            Option(
                value=_KEY,
                label='A /keys entry',
                description=f'Pick a saved key, or type a token (masked), saved in /keys as {KEY_NAME}.',
            ),
            Option(value=_NO_KEY, label='No API key', description='Sign in to Grain in the browser instead.'),
        ],
        current=_NO_KEY if connection.key is None else _KEY,
        description=f'Only the key name is saved. {KEY_NAME} in the environment overrides this while it is set.',
    )
    if source is None:
        return [_UNCHANGED]
    if source == _NO_KEY:
        return await _use_sign_in(dialogs, connection=connection)
    token = await _KEY_SLOT.choose(dialogs, label='Grain access token')
    if token is None:
        return [_UNCHANGED]
    connection.key = token
    await to_thread.run_sync(connection.mark_configured)
    return [f'Grain uses the /keys entry {token.name} from the next prompt.']


async def _use_sign_in(dialogs: Dialogs, *, connection: GrainConnection) -> list[str]:
    """Forget the chosen `/keys` entry, then sign in through the browser unless a sign-in is stored."""
    await to_thread.run_sync(_KEY_SLOT.clear)
    connection.key = None
    await to_thread.run_sync(connection.mark_configured)
    chosen = 'Grain uses no /keys entry, so it uses the browser sign-in.'
    if await is_signed_in(SIGN_IN):
        return [chosen]
    return [chosen, await sign_in_now(SIGN_IN, dialogs)]


TOKEN_ROW = 'token'
_BOOLEANS = ('true', 'false')
_ROWS = (
    FieldRow(
        key=TOKEN_ROW,
        label='Token',
        description=(
            f'Enter picks a /keys entry, types a new token (masked, saved in /keys as {KEY_NAME}), or chooses '
            f'"No API key" for the browser sign-in. Only the key name is saved. {KEY_NAME} in the environment '
            'overrides this while it is set.'
        ),
        default='browser sign-in',
    ),
    FieldRow(
        key='read_only',
        label='Tools',
        description='Read-only offers only the tools Grain marks read-only. All tools also lets the agent create '
        'clips and tag meetings.',
        default='true',
        choices=_BOOLEANS,
        choice_labels={'true': 'read-only', 'false': 'all tools'},
        allow_custom=False,
    ),
    FieldRow(
        key='include_instructions',
        label='Server instructions',
        description="Pass Grain's own instructions for its tools to the agent.",
        default='true',
        choices=_BOOLEANS,
        choice_labels={'true': 'included', 'false': 'left out'},
        allow_custom=False,
    ),
)


class GrainForm(ModelFieldSource[GrainSettings]):
    """The Grain settings menu's rows; every edit is saved to the plugin settings at once."""

    def __init__(self, connection: GrainConnection) -> None:
        """The token row reads and edits `connection`, so it applies to the next prompt without a reload."""
        super().__init__(connection.host, GrainSettings, title='Grain', rows=_ROWS)
        self.connection = connection

    def current(self, row: FieldRow) -> str:
        """The token source by name, or a setting as `true`/`false`."""
        if row.key != TOKEN_ROW:
            return super().current(row)
        source = self.connection.source
        if source is None:
            return f'{KEY_NAME} (environment)'
        return f'/keys: {source.name}' if isinstance(source, KeyReference) else row.default

    def problem(self, row: FieldRow, text: str) -> str | None:
        """The token row is chosen through its action, so only settings are checked."""
        return None if row.key == TOKEN_ROW else super().problem(row, text)

    def apply(self, row: FieldRow, raw: str) -> str:
        """Save one setting."""
        super().apply(row, raw)
        return self._saved(row)

    def reset(self, row: FieldRow) -> str:
        """Put a setting back to its default; the token row has no default to go back to."""
        if row.key == TOKEN_ROW:
            return 'Choose "No API key" to go back to the browser sign-in.'
        super().reset(row)
        return self._saved(row)

    def _saved(self, row: FieldRow) -> str:
        return f'Grain {row.label.lower()}: {row.display(self.current(row))}. Saved; applies to the next prompt.'
