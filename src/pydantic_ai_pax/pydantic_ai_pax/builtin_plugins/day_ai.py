"""Use Day AI, signed in in the browser or with a token from /keys.

The built-in `day_ai` plugin: harness `DayAI`, with a browser sign-in by default or a token from `/keys`.

Settings hold `DayAI`'s non-secret options and at most the name of a `/keys` entry, never a token; the menu that
`/plugins configure day_ai` opens, also shown in the web UI's plugins panel, edits them. The browser sign-in works the
way `/mcp` does for an OAuth server: FastMCP's flow, with tokens kept in the keyring under `mcp-plugin_day_ai`. `/mcp` server
names cannot contain underscores, so that credential never belongs to one of your servers. The environment is not read.

The sign-in runs only from that menu or `/day-ai login`, never while loading or in a prompt; see
`pydantic_ai_pax.plugins.sign_in`.
"""

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Generic, Literal, cast

from anyio import to_thread
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.day_ai import DayAI
from pydantic_ai_pax.builtin_plugins.integration_auth import AUTH_FEATURE, older_auth
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.api_keys import KeyReference, SavedKey, load_keys
from pydantic_ai_pax.mcp import OAuthSignIn
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.keys import choose_key
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, Option, SettingsMenu
from pydantic_ai_pax.plugins.sign_in import (
    is_signed_in,
    sign_in_command,
    sign_in_now,
    status as sign_in_status,
    warn_if_signed_out,
)

DAY_AI_MCP_URL = 'https://day.ai/api/mcp'
"""The hosted MCP endpoint harness `DayAI` connects to; Day AI has no other."""

KEY_NAME = 'DAY_AI_ACCESS_TOKEN'
"""The conventional `/keys` label, the variable harness `DayAI` documents. Only a label; not read from the environment."""

TOKEN_ACCOUNT = 'plugin_day_ai'
"""The token store name, so the keyring credential is `mcp-plugin_day_ai`."""

SETUP = 'Run /plugins configure day_ai to choose a token in /keys or browser sign-in.'
SIGN_IN = OAuthSignIn(
    name=TOKEN_ACCOUNT, renamed_from='day_ai', service='Day AI', setup='/day-ai login', url=DAY_AI_MCP_URL
)
"""The browser sign-in; its tokens are the keyring credential `mcp-plugin_day_ai`."""


class DayAISettings(BaseModel):
    """The JSON a `day_ai` declaration may carry: `DayAI`'s non-secret options and the name of its token."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    auth: Literal['browser', 'key'] = Field(
        default='browser', description="'browser' (the default) for browser sign-in, or the saved API key `key`."
    )
    key: KeyReference | None = Field(
        default=None, description='The saved API key in /keys to connect with; always set with key sign-in.'
    )
    include_instructions: bool = Field(default=True, description="Forward the server's instructions to the agent.")

    @model_validator(mode='before')
    @classmethod
    def _older_auth(cls, data: object) -> object:
        """Earlier builds saved `oauth`, `null` for an automatic choice, or the key's reference as `auth`.

        Key sign-in always saves a reference, `DAY_AI_ACCESS_TOKEN` unless one is chosen, so `/keys` refuses to rename it.
        """
        data = older_auth(data, values={'oauth': 'browser', None: 'browser'}, key='key')
        if not isinstance(data, dict):  # pragma: no cover -- settings are always JSON objects.
            return data
        saved = cast(dict[str, object], data)
        if saved.get('auth') == 'key' and saved.get('key') is None:
            return {**saved, 'key': {'name': KEY_NAME}}
        return saved

    @property
    def key_name(self) -> str:
        """The `/keys` entry key sign-in uses."""
        return KEY_NAME if self.key is None else self.key.name


class DayAIPlugin(Plugin[DayAISettings, DepsT]):
    """`DayAI` with a browser sign-in made from the menu or `/day-ai login`, or a `/keys` token resolved per run."""

    requires = {'auth': [AUTH_FEATURE], 'key': [AUTH_FEATURE]}

    def __init__(self, host: PluginHost[DepsT], settings: DayAISettings) -> None:
        super().__init__(host, settings)
        self._oauth_for_run = SIGN_IN.for_run(
            lambda client: DayAI[DepsT](
                defer_loading=True, client=client, include_instructions=self.settings.include_instructions
            )
        )

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if self.settings.auth == 'key':
            return (
                DayAI[DepsT](
                    defer_loading=True,
                    auth=SavedKey(name=self.settings.key_name, setup=SETUP),
                    include_instructions=self.settings.include_instructions,
                ),
            )
        return (self.for_run,)

    def get_commands(self) -> Sequence[Command]:
        command = sign_in_command('day-ai', SIGN_IN, status=self._status_command)
        return (command, replace(command, name='day_ai', description='Deprecated: use /day-ai'))

    async def _status_command(self) -> str:
        return await to_thread.run_sync(_status, self.current_settings(), abandon_on_cancel=True)

    async def for_run(self, ctx: RunContext[DepsT]) -> DayAI[DepsT] | None:
        return await self._oauth_for_run(ctx)

    def settings_menu(self) -> SettingsMenu:
        source = DayAISource(self.host)
        return SettingsMenu(source=source, actions={'auth': partial(_choose_auth, source)})

    async def on_session_start(self, event: SessionStart) -> None:
        if self.settings.auth == 'key':
            name = self.settings.key_name
            if name not in await to_thread.run_sync(load_keys):
                # Each run fails closed until the key is saved.
                self.host.warn(f'Day AI has no token: {name} is not in /keys. {SETUP}')
            return
        await warn_if_signed_out(SIGN_IN, self.host.console)


_KEY = 'key'
_AUTH = FieldRow(
    key='auth',
    label='Sign-in',
    description=(
        'How Day AI connects. Browser sign-in, the default, keeps its tokens in the keyring; choosing it signs in '
        'now if needed, and /day-ai login signs in again later. A key lives in /keys and plugin settings keep only '
        'its name, so any plugin naming the same key shares it.'
    ),
    default='browser',
    choices=('browser', _KEY),
    choice_labels={'browser': 'browser sign-in', _KEY: 'choose or enter a key in /keys...'},
    allow_custom=False,
)
_INSTRUCTIONS = FieldRow(
    key='include_instructions',
    label='Server instructions',
    description="Whether the Day AI server's own instructions reach the agent.",
    default='true',
    choices=('true', 'false'),
    choice_labels={'true': 'forwarded', 'false': 'left out'},
    allow_custom=False,
)


class DayAISource(ModelFieldSource[DayAISettings], Generic[DepsT]):
    """The settings menu's rows, read from and saved straight to the plugin's settings."""

    title = 'Day AI'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        """Every edit goes through `host.save_settings`."""
        super().__init__(host, DayAISettings, title=self.title)

    def rows(self) -> list[FieldRow]:
        """Every option, with a chosen key marked when it is gone from `/keys`."""
        settings = self.settings
        missing = settings.auth == 'key' and settings.key_name not in load_keys()
        return [replace(_AUTH, note='missing from /keys') if missing else _AUTH, _INSTRUCTIONS]

    def current(self, row: FieldRow) -> str:
        """The value as the menu shows it: a key's name or `browser`."""
        if row.key == 'auth':
            settings = self.settings
            return settings.key_name if settings.auth == 'key' else settings.auth
        return super().current(row)

    def save(self, settings: DayAISettings) -> None:
        """Browser sign-in keeps no key, so `/keys` can rename the one it used."""
        super().save(settings if settings.auth == 'key' else settings.model_copy(update={'key': None}))

    def updated(self, row: FieldRow, raw: str) -> DayAISettings:
        """The Sign-in row also takes a `/keys` entry's name, as `current` shows it, meaning key sign-in with it."""
        if row.key != 'auth' or raw in _AUTH.choices:
            return super().updated(row, raw)
        return super().updated(row, _KEY).model_copy(update={'key': KeyReference.model_validate({'name': raw})})


def _status(settings: DayAISettings) -> str:
    """How the next run connects, reading `/keys` or the keyring; call it off the loop."""
    if settings.auth == 'browser':
        return sign_in_status(SIGN_IN)
    name = settings.key_name
    if name in load_keys():
        return f'Day AI uses {name} from /keys.'
    return f'Day AI uses {name}, which is missing from /keys, so runs fail. {SETUP}'


async def _choose_auth(source: DayAISource[DepsT], dialogs: Dialogs) -> list[str]:
    """The Sign-in row: browser sign-in, signing in now if needed, or a key picked or entered in `/keys`."""
    picked = await dialogs.choose(
        title=f'Choose {_AUTH.label}',
        options=[Option(value=choice, label=_AUTH.display(choice)) for choice in _AUTH.choices],
        current=source.settings.auth,
    )
    if picked is None:
        return []
    if picked == 'browser':
        saved = await to_thread.run_sync(source.apply, _AUTH, 'browser')
        if await is_signed_in(SIGN_IN):
            return [saved]
        return [saved, await sign_in_now(SIGN_IN, dialogs)]
    label = f'Day AI access token (saved in /keys as {KEY_NAME})'
    reference = await choose_key(name=KEY_NAME, label=label, dialogs=dialogs)
    if reference is None:
        return []
    await to_thread.run_sync(lambda: source.save(source.settings.model_copy(update={'auth': 'key', 'key': reference})))
    return [f'Day AI uses the saved key {reference.name}. Manage it in /keys.']
