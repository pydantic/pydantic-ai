"""Use Slack as yourself, signed in in the browser or with a token from /keys.

The built-in `slack` plugin: harness `Slack`, set up in the settings menu that `/plugins configure slack` opens, or
in the web UI's plugins panel.

It connects as the user in one of two ways. A browser sign-in through the user's own Pax Slack app (`slack_app`)
keeps rotating tokens in the credential store. A user token from `/keys` is referenced by name only, so `/keys`
refuses to rename it while Slack uses it. The plugin's settings hold only non-secret options and the app's public
Client ID.
"""

import os
import webbrowser
from collections.abc import Sequence
from dataclasses import replace
from typing import Generic, Literal

from anyio import to_thread
from pydantic import BaseModel, ConfigDict, Field

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.slack import Slack
from pydantic_ai_pax import slack_app
from pydantic_ai_pax.builtin_plugins.key_slot import builtin_key_slot
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.api_keys import KeyReference, load_keys
from pydantic_ai_pax.pkce import PKCESignIn
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.keys import browser_sign_in
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, SettingsMenu
from pydantic_ai_pax.ui.browser import open_browser

TOKEN_NAME = 'SLACK_USER_TOKEN'
"""The `/keys` label a newly entered token is saved under: harness `Slack`'s documented name, not an exported variable."""
SETUP = 'Run /plugins configure slack to choose its user token from /keys.'

_ACCOUNT = 'slack'
_KEY_SLOT = builtin_key_slot(_ACCOUNT, default_name=TOKEN_NAME, service='Slack', setup=SETUP)
_SIGN_IN = slack_app.session('any', read_only=True)
"""The browser sign-in to forget: every app's tokens are kept under the one `slack_app.ACCOUNT`."""


class SlackSettings(BaseModel):
    """The JSON a `slack` declaration may carry. Settings are stored in plaintext, so the token is not one of them."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    auth: Literal['key', 'browser'] = Field(
        default='key', description='Connect with a user token from /keys, or sign in through your Slack app.'
    )
    client_id: str | None = Field(
        default=None,
        pattern=slack_app.CLIENT_ID_PATTERN,
        description="Your Pax Slack app's Client ID, for browser sign-in. It is public, not a secret.",
    )
    read_only: bool = Field(
        default=True,
        description='Keep only the tools Slack marks read-only, so the agent cannot post or edit as you.',
    )
    include_instructions: bool = Field(default=True, description="Forward the Slack server's instructions.")


class SlackConnection(BaseModel):
    """What the menu saves in the credential store: the name of a `/keys` entry, never its value."""

    model_config = ConfigDict(extra='forbid', frozen=True)
    token: KeyReference


class _NotSetUpError(UserError):
    """Slack was never set up: no key chosen, or no app for browser sign-in. Turns skip Slack without a warning."""


class SlackPlugin(Plugin[SlackSettings, DepsT]):
    """`Slack` with a token resolved for each run; a run without one gets no Slack tools."""

    credentials = (_KEY_SLOT, _SIGN_IN)

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return (self._for_run,)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command.subcommands(
                'slack',
                'Show how Slack connects (/slack status); settings: /plugins configure slack.',
                {'status': self._status},
                default='status',
                during_turn=True,
            ),
        )

    async def _status(self) -> str:
        return await to_thread.run_sync(status, self.current_settings(), abandon_on_cancel=True)

    async def on_session_start(self, event: SessionStart) -> None:
        await self._token(self.settings)  # Says now why Slack's tools are off, not only at the first run.

    async def _for_run(self, ctx: RunContext[DepsT]) -> Slack[DepsT] | None:
        settings = self.current_settings()
        token = await self._token(settings)
        if token is None:
            return None
        return Slack[DepsT](
            defer_loading=True,
            auth=token,
            read_only=settings.read_only,
            include_instructions=settings.include_instructions,
        )

    async def _token(self, settings: SlackSettings) -> str | None:
        """The token runs connect with now, or `None`, with a warning when Slack is set up but cannot connect."""
        try:
            if settings.auth == 'browser':
                return await signed_in_token(settings)
            # `/keys` takes a cross-process lock that can wait up to 20 seconds; keep it off the event loop.
            return await to_thread.run_sync(connected_token)
        except _NotSetUpError:
            return None  # Not set up yet: `/plugins` and the settings menu say so, so runs stay quiet.
        except UserError as exc:
            self.host.warn(f'Slack tools are off. {exc}')
            return None

    def settings_menu(self) -> SettingsMenu:
        return SettingsMenu(
            source=SlackSource(self.host),
            actions={'token': self._pick_token, 'client_id': self._set_up_app, 'account': self._sign_in},
        )

    async def _pick_token(self, dialogs: Dialogs) -> list[str]:
        """The User token row: pick a saved key, or save a new user token in `/keys`; Slack keeps only its name."""
        label = f'Slack user token (xoxp-); a new one is saved in /keys as {TOKEN_NAME}'
        try:
            reference = await _KEY_SLOT.choose(dialogs, label=label, check=user_token_only)
            if reference is None:
                return []
        except (ValueError, UserError) as exc:
            return [str(exc)]
        return [f'Slack uses the saved key {reference.name}. Manage it in /keys.']

    async def _set_up_app(self, dialogs: Dialogs) -> list[str]:
        """The Slack app row: open Slack's create-app page when there is no app yet, take its Client ID, then sign in."""
        source = SlackSource(self.host)
        url = slack_app.create_app_url()
        if source.settings.client_id is None:  # With an app set up, this only changes the ID; R starts over.
            try:
                await to_thread.run_sync(open_browser, url)
            except webbrowser.Error:
                pass  # The dialog shows the link either way.
        client_id = await dialogs.text(
            title="Paste your Pax Slack app's Client ID (Basic Information > App Credentials)",
            label='Client ID',
            placeholder='Looks like 1234567890.1234567890',
            check=lambda text: source.problem(_APP, text),
            description=f'To create the app, open this URL, pick a workspace, and click Create:\n\n{url}',
        )
        if not client_id:
            return []
        return [await to_thread.run_sync(source.apply, _APP, client_id), *await self._sign_in(dialogs)]

    async def _sign_in(self, dialogs: Dialogs) -> list[str]:
        """The Browser sign-in row: sign in with PKCE behind a waiting screen that shows the link."""
        session = SlackSource(self.host).session()
        if session is None:
            return ['Set up the Slack app first (Slack app row).']
        try:
            if not await browser_sign_in(session, dialogs):
                return ['Slack sign-in cancelled.']
        except UserError as exc:
            return [str(exc)]
        return ['Signed in to Slack. Tokens are kept in the OS credential store and renew themselves.']


async def signed_in_token(settings: SlackSettings) -> str:
    """The browser sign-in's access token, renewed when close to expiry."""
    if settings.client_id is None:
        raise _NotSetUpError('Set up your Slack app: run /plugins configure slack.')
    return await slack_app.session(settings.client_id, read_only=settings.read_only).token()


def connected_token() -> str:
    """The chosen key's current value, so replacing it in `/keys` reaches the next turn and deleting it fails closed."""
    token = _KEY_SLOT.resolve()
    if token is None:
        if os.environ.get(TOKEN_NAME):
            raise UserError(f'Pax does not read {TOKEN_NAME} from the environment. {SETUP}')
        raise _NotSetUpError(SETUP)
    return token


def status(settings: SlackSettings) -> str:
    """How the next run connects, as one line; reads the credential store, so call it off the loop."""
    if settings.auth == 'browser':
        if settings.client_id is None:
            return 'Slack has no app for browser sign-in yet. Run /plugins configure slack.'
        if slack_app.session(settings.client_id, read_only=settings.read_only).signed_in():
            return 'Slack uses the browser sign-in.'
        return 'Not signed in to Slack. Run /plugins configure slack to sign in.'
    try:
        connection = saved_connection()
    except UserError as exc:
        return str(exc)
    if connection is None:
        return f'Slack has no user token. {SETUP}'
    name = connection.token.name
    if name in load_keys():
        return f'Slack uses {name} from /keys.'
    return f'Slack uses {name}, which is missing from /keys. {SETUP}'


def saved_connection() -> SlackConnection | None:
    """The saved key reference, or `None` when no key was chosen."""
    reference = _KEY_SLOT.load()
    return None if reference is None else SlackConnection(token=reference)


def save_connection(reference: KeyReference) -> None:
    """Persist the key's name; `save_key_connection` checks it still exists under the `/keys` lock."""
    _KEY_SLOT.save(reference)


def user_token_only(value: str) -> None:
    """Slack's MCP server acts as a user; it rejects bot tokens, so catch one before saving it."""
    if value.startswith('xoxb-'):
        raise ValueError("That is a bot token (xoxb-). Slack's MCP server accepts only user tokens (xoxp-).")


_AUTH = FieldRow(
    key='auth',
    label='Sign-in',
    description=(
        'How Slack connects as you: a user token (xoxp-) from /keys, or a browser sign-in through your own Pax '
        'Slack app, which renews itself. Both act as you in the workspace they belong to.'
    ),
    default='key',
    choices=('key', 'browser'),
    choice_labels={'key': 'User token from /keys', 'browser': 'Browser sign-in (your Slack app)'},
    allow_custom=False,
)
_APP = FieldRow(
    key='client_id',
    label='Slack app',
    description=(
        "Enter opens Slack's create-app page filled in for Pax. Pick the workspace, click Create, then paste the "
        "Client ID from the app's Basic Information page; the browser sign-in follows. The Client ID is not a "
        'secret, and no client secret is needed. R forgets the app and signs out.'
    ),
    default='(not set up)',
)
_SIGNED_IN = FieldRow(
    key='account',
    label='Browser sign-in',
    description='Enter signs in through the browser again, for example as another user. R signs out.',
    default='signed out',
)
_TOKEN = FieldRow(
    key='token',
    label='User token',
    description=(
        'The /keys entry Slack connects with. Enter picks a saved key or saves a new user token (xoxp-) as '
        f'{TOKEN_NAME}; only the name is saved for Slack. The token decides the workspace and user, so pick '
        "another key to use another workspace. Slack's MCP server rejects bot tokens (xoxb-). R forgets the choice."
    ),
    default='(not chosen)',
)
_ROWS = (
    FieldRow(
        key='read_only',
        label='Tools',
        description='Read-only keeps only the tools Slack marks read-only, so the agent cannot post or edit as you.',
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'read-only', 'false': 'read and write'},
        allow_custom=False,
    ),
    FieldRow(
        key='include_instructions',
        label='Server instructions',
        description="Whether the Slack server's own instructions reach the agent.",
        default='true',
        choices=('true', 'false'),
        choice_labels={'true': 'forwarded', 'false': 'left out'},
        allow_custom=False,
    ),
)


class SlackSource(ModelFieldSource[SlackSettings], Generic[DepsT]):
    """The settings menu's rows: credentials from the credential store, the rest from plugin settings."""

    title = 'Slack'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        """Option edits go through `host.save_settings`; credentials go to the credential store."""
        super().__init__(host, SlackSettings, title=self.title)

    def session(self) -> PKCESignIn | None:
        """The browser sign-in for the configured app, if one is set up."""
        settings = self.settings
        if settings.client_id is None:
            return None
        return slack_app.session(settings.client_id, read_only=settings.read_only)

    def rows(self) -> list[FieldRow]:
        """Sign-in first, then only the credential rows it uses, each marked when it needs attention."""
        if self.settings.auth == 'browser':
            credentials = [replace(_APP, note=self._app_note()), _SIGNED_IN]
        else:
            credentials = [replace(_TOKEN, note=self._token_note())]
        return [_AUTH, *credentials, *_ROWS]

    def current(self, row: FieldRow) -> str:
        """The value as the user would type it."""
        if row.key == 'account':
            session = self.session()
            return 'signed in' if session is not None and session.signed_in() else row.default
        if row.key == 'token':
            try:
                connection = saved_connection()
            except UserError:
                return '(invalid)'
            return connection.token.name if connection else row.default
        return super().current(row)

    def apply(self, row: FieldRow, raw: str) -> str:
        """Save immediately; the loader loads the plugin again when the menu closes."""
        saved = super().apply(row, raw)
        if row.key == 'read_only' and raw == 'false' and self.settings.auth == 'browser':
            return f'{saved} Sign in again (Browser sign-in row) so Slack grants the write scopes.'
        return saved

    def reset(self, row: FieldRow) -> str:
        """Restore an option's default, forget the chosen key, or sign out; the last two turn Slack's tools off."""
        if row.key == 'token':
            _KEY_SLOT.clear()
            return 'Slack no longer uses a key from /keys; its tools are off until you choose one.'
        if row.key in ('client_id', 'account') and (session := self.session()):
            session.sign_out()
        if row.key == 'account':  # Not a setting: signing out is all there is to reset.
            return 'Signed out of Slack; its tools are off until you sign in again.'
        return super().reset(row)

    def _app_note(self) -> str:
        if self.settings.client_id is None:
            return 'Enter to set up'
        session = self.session()
        return '' if session is not None and session.signed_in() else 'sign in: Enter on Browser sign-in'

    def _token_note(self) -> str:
        return _KEY_SLOT.note(unset='choose a key')
