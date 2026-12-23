"""Authenticate and discover models through the native OpenRouter provider."""

from functools import partial
from typing import Annotated

import httpx
from anyio import to_thread
from pydantic import Field, SecretStr, ValidationError
from rich.console import Console
from termflow.tui import MenuBuilder, MenuItem
from termflow.tui.menu import Menu

from pydantic_ai.exceptions import UserError
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.api_keys import KeyReference, resolve_key
from pydantic_ai_pax.models.connections import (
    ModelList,
    ServedModel,
    TokenConnection,
    load_connection,
    run_connect_flow,
    save_token_connection,
    saved_connection,
)
from pydantic_ai_pax.models.key_profiles import saved_key
from pydantic_ai_pax.models.profiles import key_name, parse_model
from pydantic_ai_pax.openrouter_auth import OpenRouterAuth
from pydantic_ai_pax.ui.menus.dialogs import command_dialogs
from pydantic_ai_pax.ui.menus.key_picker import TypedKey, ask_new_key
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.rendering.rendering import markdown_style


class Connection(TokenConnection):
    """Saved OpenRouter connection; its token is required."""

    token: Annotated[SecretStr, Field(min_length=1)] | KeyReference


async def discover(connection: Connection, *, transport: httpx.AsyncBaseTransport | None = None) -> list[str]:
    """Query only the requested endpoint; do not forward credentials across redirects."""
    token = await to_thread.run_sync(partial(resolve_key, token=connection.token), abandon_on_cancel=True)
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    async with httpx.AsyncClient(transport=transport, timeout=20, follow_redirects=False) as client:
        try:
            authentication = await client.get('https://openrouter.ai/api/v1/key', headers=headers)
            authentication.raise_for_status()
            response = await client.get('https://openrouter.ai/api/v1/models', headers=headers)
            response.raise_for_status()
        except httpx.HTTPError:
            raise UserError('Model discovery failed. Check the server URL, token, and connectivity.') from None
    try:
        names = sorted({model.id for model in ModelList[ServedModel].model_validate_json(response.content).data})
    except ValidationError:
        raise UserError('The server returned an invalid model list.') from None
    if not names:
        raise UserError('The server returned no models.')
    return names


def model(name: str, *, base_url: str | None = None, api_key: str | None = None) -> OpenRouterModel:
    """Resolve a saved OpenRouter selection through core, without global API-key fallbacks.

    `api_key` names a `/keys` entry saved in `/model settings`, overriding the saved connection's token.
    """
    ref = parse_model(name)
    if api_key is not None:
        key = saved_key(api_key)
    else:
        setup = '/model add > openrouter' if ref.profile is None else f'/login {ref.account}'
        connection = saved_connection(Connection, account=ref.account, setup=setup)
        key = resolve_key(token=connection.token)
    provider = OpenRouterProvider(api_key=key, base_url=base_url)
    return OpenRouterModel(ref.name, provider=provider)


async def connect(context: CommandContext, args: list[str], *, console: Console) -> str:
    """Prompt privately, discover models, then persist only after selection; a sign-in prints through `console`."""
    if args:
        raise ValueError('Usage: /openrouter (choose browser login or enter an API key privately)')

    async def served(connection: Connection) -> dict[str, ServedModel]:
        return {name: ServedModel(id=name) for name in await discover(connection)}

    return await run_connect_flow(
        context,
        provider='openrouter',
        label='OpenRouter',
        saved=partial(load_connection, Connection, account='openrouter'),
        prompt=partial(prompt_connection, console=console),
        discover=served,
        save=partial(save_token_connection, account='openrouter'),
    )


async def prompt_connection(*, console: Console, account: str = 'openrouter') -> Connection | None:
    """Collect connection details without recording them in history; a typed key is kept for `save_token_connection`.

    A browser sign-in prints its URL through `console`, the shell's, so it lands in the transcript above
    the paste prompt instead of over the live editor.
    """
    method = await run_worker(lambda: authentication_menu().run())
    if method.cancelled or method.item is None:
        return None
    if method.item.value == 'browser':
        return Connection(token=await OpenRouterAuth(console=console).login())
    key = await ask_new_key(
        name=key_name(account), label='OpenRouter API key (https://openrouter.ai/keys)', dialogs=command_dialogs()
    )
    if key == '':
        raise ValueError('An OpenRouter API key is required.')
    if isinstance(key, TypedKey):
        return Connection(token=key.value, pending_key=key)
    return None if key is None else Connection(token=key)


def authentication_menu() -> Menu:
    """Choose browser authorization or selecting/entering an API key through `/keys`."""
    previews = {
        'browser': 'Authorize Pax on openrouter.ai.\nCredentials stay out of history.',
        'key': 'Choose a saved key from /keys,\nor enter a new API key.\nCredentials stay out of history.',
    }
    return (
        MenuBuilder('OpenRouter authentication')
        .style(markdown_style())
        .items(
            [
                MenuItem('Sign in with browser', value='browser'),
                MenuItem('Use or enter API key', value='key'),
            ]
        )
        .preview(lambda item: previews.get(str(item.value), ''))
        .footer_hint('Enter selects - Esc closes')
        .key_source(menu_key)
        .build()
    )
