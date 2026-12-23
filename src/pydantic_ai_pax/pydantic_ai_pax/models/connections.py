"""What `/model add` connections share: saved credentials, model discovery results, and the connect wizard."""

import json
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Generic, TypeVar

from anyio import to_thread
from pydantic import BaseModel, Field, JsonValue, SecretStr, ValidationError
from termflow.tui import MenuBuilder, MenuItem

from pydantic_ai.exceptions import UserError
from pydantic_ai_pax.config.api_keys import KeyReference, save_key_connection
from pydantic_ai_pax.config.credential_store import load_credentials
from pydantic_ai_pax.ui.menus.key_picker import TypedKey
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.slash_search import slash_search

if TYPE_CHECKING:
    from pydantic_ai_pax.cli.command_context import CommandContext
    from pydantic_ai_pax.config.settings_store import SettingsStore

CANCELLED = 'Connection cancelled.'


class TokenConnection(BaseModel):
    """Saved connection with a named-key reference or a legacy inline credential."""

    token: SecretStr | KeyReference
    pending_key: TypedKey | None = Field(default=None, exclude=True, repr=False)
    """A key typed at the prompt, saved in `/keys` by `save_token_connection` once a model is chosen."""


class ServedModel(BaseModel):
    """One OpenAI-compatible discovery result."""

    id: str = Field(min_length=1)


ConnectionT = TypeVar('ConnectionT', bound=BaseModel)
ServedT = TypeVar('ServedT', bound=ServedModel)


class ModelList(BaseModel, Generic[ServedT]):
    """Validated discovery response."""

    data: list[ServedT]


def save_token_connection(connection: TokenConnection, *, account: str) -> None:
    """Keep credentials out of command history and SQLite, saving a typed key in `/keys` first.

    `account` is `PROVIDER@PROFILE` for a profile.
    """
    if connection.pending_key is not None:
        connection = connection.model_copy(update={'token': connection.pending_key.save(), 'pending_key': None})
    value = connection.model_dump(mode='json')
    if isinstance(connection.token, SecretStr):
        value['token'] = connection.token.get_secret_value()
    save_key_connection(value=json.dumps(value), account=account, token=connection.token)


def load_connection(
    connection_type: type[ConnectionT], *, account: str, invalid: str = 'Stored connection is invalid.'
) -> ConnectionT | None:
    """The connection saved under `account`, if any; one that no longer validates raises `invalid`."""
    raw = load_credentials(account=account)
    if raw is None:
        return None
    try:
        return connection_type.model_validate_json(raw)
    except ValidationError:
        raise UserError(invalid) from None


def saved_connection(connection_type: type[ConnectionT], *, account: str, setup: str) -> ConnectionT:
    """The connection saved under `account`, failing with `setup` as the fix when it is missing or invalid."""
    invalid = f'Stored connection is invalid. Reconfigure through {setup}.'
    connection = load_connection(connection_type, account=account, invalid=invalid)
    if connection is None:
        raise UserError(f'Connect first through {setup}.')
    return connection


def choose_discovered_model(names: list[str], *, label: str) -> str | None:  # pragma: no cover -- terminal ownership.
    """Pick one discovered model in Termflow."""
    builder = MenuBuilder(f'{label} models').items([MenuItem(name, value=name) for name in names])
    result = slash_search(builder, footer='Enter select - Esc cancel', key_source=menu_key).run()
    return result.item.value if not result.cancelled and result.item and isinstance(result.item.value, str) else None


def connection_action(provider: str) -> str | None:  # pragma: no cover -- real terminal.
    """Reuse saved authentication or replace it from the provider menu."""
    result = (
        MenuBuilder(f'{provider} connection')
        .items([MenuItem('Browse models', value='browse'), MenuItem('Reconfigure connection', value='configure')])
        .key_source(menu_key)
        .build()
        .run()
    )
    return result.item.value if not result.cancelled and result.item and isinstance(result.item.value, str) else None


async def run_connect_flow(
    context: 'CommandContext',
    *,
    provider: str,
    label: str,
    saved: Callable[[], ConnectionT | None],
    prompt: Callable[[], Awaitable[ConnectionT | None]],
    discover: Callable[[ConnectionT], Awaitable[Mapping[str, ServedT]]],
    save: Callable[[ConnectionT], None],
    declare: Callable[[ServedT], Mapping[str, JsonValue]] | None = None,
) -> str:
    """Reuse or prompt for a connection, discover its models, then persist only after selection.

    `discover` maps each model to what the server declared about it; `declare`, when given, turns the
    selected model's declaration into `/model settings` defaults, saved only for keys not already set.
    """
    try:
        connection = await to_thread.run_sync(saved, abandon_on_cancel=True)
    except (ValidationError, UserError):
        connection = None
    if connection is not None:
        action = await run_worker(partial(connection_action, provider))
        if action is None:
            return CANCELLED
        if action == 'configure':
            connection = None
    if connection is None:
        connection = await prompt()
    if connection is None:
        return CANCELLED
    served = await discover(connection)
    selected = await run_worker(lambda: choose_discovered_model(list(served), label=label))
    if selected is None:
        return CANCELLED
    await to_thread.run_sync(partial(save, connection), abandon_on_cancel=True)
    name = f'{provider}:{selected}'
    if declare is not None and (declared := declare(served[selected])):
        await to_thread.run_sync(partial(save_declared_defaults, context.store, name, declared), abandon_on_cancel=True)
    return context.set_setting(['model', name])


def save_declared_defaults(store: 'SettingsStore', model: str, declared: Mapping[str, JsonValue]) -> None:
    """Save the server-declared `declared` defaults unless `/model settings` already holds each key."""
    saved = store.model_settings(model)
    fresh = {key: value for key, value in declared.items() if key not in saved}
    if fresh:
        store.save_model_settings(model, {**saved, **fresh})
