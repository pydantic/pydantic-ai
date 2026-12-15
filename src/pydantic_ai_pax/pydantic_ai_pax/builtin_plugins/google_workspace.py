"""Use Gmail, Calendar, and Drive through Google's hosted Workspace MCP servers.

The built-in `google_workspace` plugin: Google's hosted Workspace MCP servers, through harness `GoogleWorkspace`.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Generic, get_args

from anyio import to_thread
from pydantic import BaseModel, ConfigDict, Field

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.google_workspace import GoogleWorkspace, GoogleWorkspaceService
from pydantic_ai_pax.builtin_plugins.key_slot import builtin_key_slot
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config.api_keys import KeyReference, load_keys, resolve_key
from pydantic_ai_pax.plugins import DepsT, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.plugins.menus import Dialogs, FieldRow, ModelFieldSource, Option, SettingsMenu

TOKEN_LABEL = 'GOOGLE_ACCESS_TOKEN'
"""The `/keys` name used until `/google-workspace` picks another; a label, not an environment variable."""

ACCOUNT = 'google-workspace'
"""Credential-store account holding the chosen key's name, never its value."""

SERVICES: tuple[GoogleWorkspaceService, ...] = get_args(GoogleWorkspaceService)


class GoogleWorkspaceSettings(BaseModel):
    """The JSON a `google_workspace` declaration may carry. Plain SQLite, so the token never goes here."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    services: list[GoogleWorkspaceService] = Field(
        default_factory=lambda: list[GoogleWorkspaceService](['gmail', 'calendar', 'drive']),
        min_length=1,
        description='Workspace products to connect; the token must carry their scopes.',
    )
    read_only: bool = Field(
        default=True, description='Keep only the tools Google marks as read-only; Pax runs tools without approval.'
    )
    include_instructions: bool = Field(
        default=True, description="Pass the Google servers' own instructions to the agent."
    )


_KEY_SLOT = builtin_key_slot(
    ACCOUNT, default_name=TOKEN_LABEL, service='Google Workspace', setup='Run /google-workspace again.'
)


class Connection(BaseModel):
    """Which saved `/keys` entry the plugin authenticates with."""

    token: KeyReference


def load_connection() -> Connection:
    """The chosen key reference, defaulting to the conventional label so an existing key needs no setup."""
    return Connection(token=_KEY_SLOT.load() or KeyReference(name=TOKEN_LABEL))


def missing(name: str) -> str:
    """Explain how to supply the token, naming the key the plugin is looking for."""
    return (
        f'Google Workspace needs a Google OAuth access token in /keys as {name}. '
        'Run /google-workspace to choose a saved key or enter one.'
    )


def access_token() -> str:
    """Resolve at use time: replacing the key in /keys reaches the next turn, and a deleted key fails closed."""
    reference = load_connection().token
    if reference.name not in load_keys():
        raise UserError(missing(reference.name))
    return resolve_key(token=reference)


async def pick_key(dialogs: Dialogs) -> list[str]:
    """Pick a saved key or enter one; only the key's name is remembered outside /keys."""
    try:
        token = await _KEY_SLOT.choose(dialogs, label='Google OAuth access token')
    except UserError as exc:  # Deleted from /keys since it was picked.
        return [str(exc)]
    if token is None:
        return ['Google Workspace key unchanged.']
    return [f'Google Workspace uses the saved key {token.name} from the next turn.']


_BOOLEAN = ('true', 'false')
_DONE = 'done'
_AT_LEAST_ONE = 'Google Workspace needs at least one product.'


class SettingsSource(ModelFieldSource[GoogleWorkspaceSettings], Generic[DepsT]):
    """The `/google-workspace` rows. Every edit is saved to the plugin declaration as it is made."""

    title = 'Google Workspace'

    def __init__(self, host: PluginHost[DepsT]) -> None:
        """Read and write through `host`, so edits reach the next run without reloading."""
        super().__init__(host, GoogleWorkspaceSettings, title=self.title)

    def rows(self) -> list[FieldRow]:
        """The token's key name first, then the capability's non-secret options."""
        defaults = GoogleWorkspaceSettings()
        return [
            FieldRow(
                key='token',
                label='Access token key',
                default=TOKEN_LABEL,
                description='Which /keys entry holds the Google OAuth access token. Enter lists saved key names or '
                'asks for a new token without echoing it; only the name is stored here. r goes back to '
                f'{TOKEN_LABEL}.',
                note='name in /keys',
            ),
            FieldRow(
                key='services',
                label='Products',
                default=', '.join(defaults.services),
                description='Workspace products to connect. Enter opens a checklist; the token must '
                'carry the scopes each product needs.',
            ),
            FieldRow(
                key='read_only',
                label='Read-only tools',
                default='true',
                choices=_BOOLEAN,
                allow_custom=False,
                description='Keep only the tools Google marks as read-only. Pax runs tools without asking, so '
                'false lets the agent send, change, and delete.',
            ),
            FieldRow(
                key='include_instructions',
                label='Server instructions',
                default='true',
                choices=_BOOLEAN,
                allow_custom=False,
                description="Pass the Google servers' own instructions to the agent.",
            ),
        ]

    def current(self, row: FieldRow) -> str:
        """The value as the menu shows it; the token row shows only a key name."""
        if row.key == 'token':
            try:
                return load_connection().token.name
            except UserError:
                return '(invalid; Enter to choose again)'
        if row.key == 'services':
            return ', '.join(self.settings.services)
        return super().current(row)

    def problem(self, row: FieldRow, text: str) -> str | None:
        """The token and products are chosen through their actions; the other rows are checked by the model."""
        return None if row.key in ('token', 'services') else super().problem(row, text)

    def apply(self, row: FieldRow, raw: str) -> str:
        """Save one true/false option."""
        self.save(self.updated(row, raw))
        return f'Saved {row.label}: {raw}.'

    def reset(self, row: FieldRow) -> str:
        """Return one option to its default; for the token row, forget the chosen key name."""
        if row.key == 'token':
            _KEY_SLOT.clear()
            return f'Google Workspace uses the saved key {TOKEN_LABEL} again.'
        return super().reset(row)

    def save_services(self, services: Sequence[str]) -> None:
        """Read, validate, and save the enabled Workspace products off the event loop."""
        self.save(GoogleWorkspaceSettings.model_validate({**self.settings.model_dump(), 'services': list(services)}))

    async def edit_services(self, dialogs: Dialogs) -> list[str]:
        """Toggle products until Done or Esc; each toggle is saved, and the last product cannot be removed."""
        messages: list[str] = []
        refused = False
        while True:
            chosen = (await to_thread.run_sync(lambda: self.settings)).services
            service = await dialogs.choose(
                title='Google Workspace products',
                options=[
                    *(Option(value=name, label=f'[{"x" if name in chosen else " "}] {name}') for name in SERVICES),
                    Option(value=_DONE, label='Done'),
                ],
                description=_AT_LEAST_ONE
                if refused
                else 'Enter toggles a product and saves it. The token must carry the scopes each product needs.',
            )
            if service is None or service == _DONE:
                return messages
            refused = service in chosen and len(chosen) == 1
            if refused:
                if _AT_LEAST_ONE not in messages:
                    messages.append(_AT_LEAST_ONE)
                continue
            services = [name for name in SERVICES if (name in chosen) != (name == service)]
            await to_thread.run_sync(self.save_services, services)
            messages.append(f'Products: {", ".join(services)}.')


class GoogleWorkspacePlugin(Plugin[GoogleWorkspaceSettings, DepsT]):
    """Load without a token so `/google-workspace` is available to supply one; every run needs it."""

    credentials = (_KEY_SLOT,)

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        async def token(ctx: RunContext[DepsT]) -> str:
            # `GoogleWorkspace` drops the tools for a run whose token is empty; failing says why instead.
            return await to_thread.run_sync(access_token)

        def workspace(ctx: RunContext[DepsT]) -> GoogleWorkspace[DepsT]:
            # Built per run so `/google-workspace` edits apply to the next turn without a reload.
            settings = self.current_settings()
            return GoogleWorkspace[DepsT](
                # A fixed id, not the one derived from the products, so a loaded capability stays loaded
                # when the user changes the products mid-conversation.
                id='google_workspace',
                defer_loading=True,
                services=settings.services,
                auth=token,
                read_only=settings.read_only,
                include_instructions=settings.include_instructions,
            )

        return (workspace,)

    def get_commands(self) -> Sequence[Command]:
        command = Command.subcommands(
            'google-workspace',
            'Google Workspace settings: products, read-only tools, and the /keys token (/google-workspace status)',
            {'status': lambda: to_thread.run_sync(_status, self.current_settings(), abandon_on_cancel=True)},
            default=self.configure,
            usage='Usage: /google-workspace [status] (bare opens the settings menu)',
            during_turn=True,
        )
        return (command, replace(command, name='google_workspace', description='Deprecated: use /google-workspace'))

    def settings_menu(self) -> SettingsMenu:
        source = SettingsSource(self.host)
        return SettingsMenu(
            source=source, actions={'token': pick_key, 'services': source.edit_services}, searchable=False
        )

    async def on_session_start(self, event: SessionStart) -> None:
        try:
            await to_thread.run_sync(access_token, abandon_on_cancel=True)
        except UserError as exc:
            self.host.warn(str(exc))


def _status(settings: GoogleWorkspaceSettings) -> str:
    name = load_connection().token.name
    connection = f'Google Workspace uses {name} from /keys.' if name in load_keys() else missing(name)
    return f'{connection} Products: {", ".join(settings.services)}; read-only tools {str(settings.read_only).lower()}.'
