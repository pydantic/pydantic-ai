"""Use Notion, signed in in the browser or with a key from /keys.

The built-in `notion` plugin: harness `Notion`, connected with a browser sign-in by default or a named key from `/keys`.

Plugin settings are plaintext SQLite, so they hold only `Notion`'s non-secret options, all edited in the menu
`/plugins configure notion` opens, or the web UI's plugins panel shows. Its key row picks or enters a key in the named keystore and saves only the
name, in Pax's credential store; each run resolves it again, so replacing the key in `/keys` reaches every
plugin that shares it, and a deleted key fails the run rather than connecting.

By default Notion uses a browser sign-in kept in the keyring under `mcp-plugin_notion`; key-only sign-in uses the
chosen key instead. The sign-in runs only from that menu or `/notion login`, never while loading or in a prompt; see
`pydantic_ai_pax.plugins.sign_in`.
"""

from collections.abc import Sequence
from typing import Generic, Literal, Self

import anyio
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.notion import Notion
from pydantic_ai_pax.builtin_plugins.integration_auth import AUTH_FEATURE, older_auth
from pydantic_ai_pax.builtin_plugins.key_slot import builtin_key_slot
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.api_keys import KeyReference
from pydantic_ai_pax.mcp import OAuthSignIn
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, Option, SettingsMenu
from pydantic_ai_pax.plugins.sign_in import (
    is_signed_in,
    sign_in_now,
    sign_in_subcommands,
    sign_out_now,
    status as sign_in_status,
    warn_if_signed_out,
)

NOTION_MCP_URL = 'https://mcp.notion.com/mcp'
KEY_NAME = 'NOTION_API_KEY'
"""The `/keys` label a newly entered token is saved under, so other Notion consumers can share it."""
ACCOUNT = 'notion'
"""The credential account holding the selected key's name, never its value."""
TOKEN_ACCOUNT = 'plugin_notion'
"""The browser sign-in's token store. `/mcp` server names cannot contain `_`, so it never collides with one."""
SETUP = 'Choose one with /plugins configure notion.'
SIGN_IN = OAuthSignIn(name=TOKEN_ACCOUNT, service='Notion', setup='/notion login', url=NOTION_MCP_URL)
"""The browser sign-in; its tokens are the keyring credential `mcp-plugin_notion`."""
KEY_LABEL = f'Notion OAuth access token (saved in /keys as {KEY_NAME})'


class NotionSettings(BaseModel):
    """The JSON a `notion` declaration may carry. Secrets are not accepted here; they live in `/keys`."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    auth: Literal['browser', 'key'] = Field(
        default='browser',
        description='`browser` (the default) uses only the browser sign-in; `key` uses only the chosen key.',
    )
    read_only: bool = Field(default=True, description='Keep only the tools the server marks as read-only.')
    include_instructions: bool = Field(default=True, description="Forward the server's instructions to the agent.")

    @model_validator(mode='before')
    @classmethod
    def _older_auth(cls, data: object) -> object:
        """Earlier builds saved `oauth`, or `null` for an automatic choice; both mean the browser sign-in."""
        return older_auth(data, values={'oauth': 'browser', None: 'browser'})


_KEY_SLOT = builtin_key_slot(ACCOUNT, default_name=KEY_NAME, service='Notion', setup=SETUP)


def selected_key() -> KeyReference | None:
    """The key chosen in the settings menu, or `None`. Only the name is stored."""
    return _KEY_SLOT.load()


def select_key(reference: KeyReference) -> None:
    """Remember `reference` as Notion's key, under the `/keys` lock so it cannot race a rename."""
    _KEY_SLOT.save(reference)


def _requirements(settings: NotionSettings) -> dict[str, list[str]]:
    return {'auth': [AUTH_FEATURE]} if settings.auth == 'browser' else {}


class NotionPlugin(Plugin[NotionSettings, DepsT]):
    """Choose the connection per run, so a new key, a sign-in, or a logout applies without a reload."""

    @classmethod
    def from_host(cls, host: PluginHost[DepsT]) -> Self:
        # Older builds accept `key`, so only the new `browser` value is tagged for them to drop.
        return cls(host, host.settings(NotionSettings, requires=_requirements))

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        settings = self.settings
        if settings.auth == 'browser':
            return (
                SIGN_IN.for_run(
                    lambda client: Notion[DepsT](
                        defer_loading=True,
                        client=client,
                        read_only=settings.read_only,
                        include_instructions=settings.include_instructions,
                    )
                ),
            )
        return (self._connect_key,)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command.subcommands(
                'notion',
                'Sign in to Notion in the browser, sign out, or show how it connects (/notion login|logout|status).',
                {**sign_in_subcommands(SIGN_IN), 'logout': self._logout, 'status': self._status},
                default='status',
                usage='Usage: /notion [login | logout | status] (settings and the key: /plugins configure notion)',
                during_turn=True,
            ),
        )

    def settings_menu(self) -> SettingsMenu:
        source = NotionSource(self.host)
        return SettingsMenu(source=source, actions={'key': source.pick_key, 'auth': source.pick_auth})

    async def on_session_start(self, event: SessionStart) -> None:
        # Here rather than on load, so the keyring read does not block the shell's loop.
        if self.settings.auth == 'browser':
            await warn_if_signed_out(SIGN_IN, self.host.console)
            return
        try:
            reference = await anyio.to_thread.run_sync(selected_key, abandon_on_cancel=True)
        except UserError:
            return  # Each run reports the invalid selection.
        if reference is None:
            self.host.warn(f'Notion has no key selected, so runs fail. {SETUP}')

    async def _connect_key(self, _: RunContext[DepsT]) -> Notion[DepsT]:
        settings = self.settings
        token = await anyio.to_thread.run_sync(_KEY_SLOT.resolve, abandon_on_cancel=True)
        if token is None:
            raise UserError(f'No Notion key is selected. {SETUP}')
        return Notion[DepsT](
            defer_loading=True,
            auth=token,
            read_only=settings.read_only,
            include_instructions=settings.include_instructions,
        )

    async def _logout(self) -> str:
        await anyio.to_thread.run_sync(_KEY_SLOT.clear, abandon_on_cancel=True)
        return f'{await sign_out_now(SIGN_IN)} Cleared the selected key; the key itself stays in /keys.'

    async def _status(self) -> str:
        if self.settings.auth == 'key':
            reference = await anyio.to_thread.run_sync(selected_key, abandon_on_cancel=True)
            if reference is None:
                return f'No Notion key is selected. {SETUP}'
            return f'Notion connects with {reference.name} from /keys.'
        return await anyio.to_thread.run_sync(sign_in_status, SIGN_IN, abandon_on_cancel=True)


_KEY = FieldRow(
    key='key',
    label='Key',
    description=(
        f'The saved API key in /keys that Notion connects with. Enter picks a saved key or saves a new one there '
        f'as {KEY_NAME}; only its name is kept, and Sign-in switches to key only. Any plugin naming the same key '
        'shares it. R clears the choice, so Notion uses the browser sign-in (/notion login) instead.'
    ),
    default='(none)',
)
_AUTH = FieldRow(
    key='auth',
    label='Sign-in',
    description='Browser, the default, uses the browser sign-in and keeps its tokens in the keyring; choosing it '
    'signs in now if needed, and /notion login signs in again later. Key only uses the chosen key and never the '
    'browser sign-in, for headless and remote machines.',
    default='browser',
    choices=('browser', 'key'),
    choice_labels={'browser': 'browser', 'key': 'key only'},
    allow_custom=False,
)
_ROWS = (
    _KEY,
    _AUTH,
    FieldRow(
        key='read_only',
        label='Tools',
        description='Read-only keeps only the tools the Notion server marks as read-only, so the agent cannot '
        'change pages.',
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'read-only', 'false': 'read and write'},
        allow_custom=False,
    ),
    FieldRow(
        key='include_instructions',
        label='Server instructions',
        description="Whether the Notion server's own instructions reach the agent.",
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'forwarded', 'false': 'left out'},
        allow_custom=False,
    ),
)


class NotionSource(ModelFieldSource[NotionSettings], Generic[DepsT]):
    """The settings menu's rows, read from and saved straight to the plugin's settings and `/keys` choice."""

    title = 'Notion'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        """Every option edit goes through `host.save_settings`."""
        super().__init__(host, NotionSettings, title=self.title, rows=_ROWS)

    def current(self, row: FieldRow) -> str:
        """The value as the user would type it."""
        if row.key == 'key':
            try:
                reference = selected_key()
            except UserError:
                return '(invalid; choose again)'
            return reference.name if reference else row.default
        return super().current(row)

    def reset(self, row: FieldRow) -> str:
        """Restore one option's default, or forget the chosen key (the key itself stays in `/keys`)."""
        if row.key == 'key':
            _KEY_SLOT.clear()
            if self.settings.auth == 'key':
                self.apply(_AUTH, 'browser')
            return 'Notion no longer uses a saved key and uses the browser sign-in. The key itself stays in /keys.'
        return super().reset(row)

    async def pick_key(self, dialogs: Dialogs) -> list[str]:
        """The Key row: pick a saved key or save a new one in `/keys`, then switch Sign-in to key only."""
        reference = await _KEY_SLOT.choose(dialogs, label=KEY_LABEL)
        if reference is None:
            return []
        messages = [f'Notion uses the saved key {reference.name}. Manage it in /keys.']
        # A chosen key is used only with key-only sign-in, so choosing one switches to it.
        if not await anyio.to_thread.run_sync(self._uses_key):
            await anyio.to_thread.run_sync(self.apply, _AUTH, 'key')
            messages.append(f'Saved {_AUTH.label}: {_AUTH.display("key")}.')
        return messages

    async def pick_auth(self, dialogs: Dialogs) -> list[str]:
        """The Sign-in row: choosing the browser signs in now when not signed in yet."""
        picked = await dialogs.choose(
            title=f'Choose {_AUTH.label}',
            options=[Option(value=choice, label=_AUTH.display(choice)) for choice in _AUTH.choices],
            current=await anyio.to_thread.run_sync(self.current, _AUTH),
        )
        if picked is None:
            return []
        saved = await anyio.to_thread.run_sync(self.apply, _AUTH, picked)
        if picked != 'browser' or await is_signed_in(SIGN_IN):
            return [saved]
        return [saved, await sign_in_now(SIGN_IN, dialogs)]

    def _uses_key(self) -> bool:
        return self.settings.auth == 'key'
