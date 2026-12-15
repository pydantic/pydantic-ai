"""Connect to a trusted server with an OpenAI- or Anthropic-compatible API, such as vLLM, and list its `/v1/models`."""

import json
import os
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING

import httpx
import httpx2
from anyio import to_thread
from openai import AsyncOpenAI
from prompt_toolkit import PromptSession
from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    SecretStr,
    TypeAdapter,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
)
from termflow.tui import MenuBuilder, MenuItem
from typing_extensions import override

from pydantic_ai.exceptions import UserError
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.openai import OpenAIAPIKey
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.providers.vllm import VLLMProvider
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.api_keys import KeyReference, resolve_key, save_key_connection
from pydantic_ai_pax.config.credential_store import load_credentials
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models import COMPATIBLE, DEPRECATED_CONNECTIONS
from pydantic_ai_pax.models.profiles import key_name, parse_model
from pydantic_ai_pax.ui.menus.dialogs import command_dialogs
from pydantic_ai_pax.ui.menus.key_picker import TypedKey, ask_new_key
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, run_worker
from pydantic_ai_pax.ui.menus.slash_search import slash_search

if TYPE_CHECKING:
    from pydantic_ai.models.anthropic import AnthropicModel

OPENAI, ANTHROPIC = COMPATIBLE

MAX_RETRIES = 5
"""Retries per request, with the OpenAI SDK's exponential backoff and jitter (0.5s doubling to 8s)."""


class RetryingClient(AsyncOpenAI):
    """Also retry 403: a gateway in front of a server, such as Cloudflare, can send one under load for a valid key.

    Bounded by `max_retries` like every other retry, so a revoked key still fails. 401 is not retried.
    """

    @override
    def _should_retry(self, response: httpx2.Response) -> bool:
        if super()._should_retry(response):
            return True
        return response.status_code == 403 and response.headers.get('x-should-retry') != 'false'


class RetryingProvider(OpenAICompatibleProvider):
    """Core's OpenAI-compatible provider with a `RetryingClient`; it still owns, refreshes, and closes its HTTP client."""

    @override
    def _create_openai_client(
        self,
        *,
        base_url: str | None,
        api_key: OpenAIAPIKey | None,
        http_client: httpx.AsyncClient | httpx2.AsyncClient | None,
        default_headers: Mapping[str, str] | None = None,
    ) -> AsyncOpenAI:
        return RetryingClient(
            base_url=base_url,
            api_key=api_key,
            # As in core: OpenAI 3 accepts legacy HTTPX at runtime, outside its type annotations.
            http_client=self._get_http_client(http_client),  # pyright: ignore[reportArgumentType]
            default_headers=default_headers,
            max_retries=MAX_RETRIES,
        )


class Connection(BaseModel):
    """Saved connection with a named-key reference or a legacy inline credential."""

    url: str
    token: SecretStr | KeyReference = Field(default_factory=lambda: SecretStr(''))
    pending_key: TypedKey | None = Field(default=None, exclude=True, repr=False)
    """A key typed at `prompt_connection`, saved in `/keys` by `save_connection` once a model is chosen."""


class ServedModel(BaseModel):
    """One OpenAI-compatible discovery result."""

    id: str = Field(min_length=1)
    max_model_len: int | None = None
    """The context length vLLM serves the model with; LoRA cards and other servers omit it."""
    context_length: int | None = None
    """The context length OpenAI-compatible proxies and gateways advertise when `max_model_len` is omitted."""

    @field_validator('max_model_len', 'context_length', mode='wrap')
    @classmethod
    def optional_length(cls, value: object, handler: ValidatorFunctionWrapHandler) -> int | None:
        """Drop a length that is not a positive whole number instead of rejecting the model list."""
        if isinstance(value, bool):
            return None
        try:
            parsed = handler(value)
        except ValidationError:
            return None
        return parsed if isinstance(parsed, int) and parsed > 0 else None

    @property
    def context_window(self) -> int | None:
        """The advertised context window: vLLM's `max_model_len`, falling back to `context_length`."""
        return self.max_model_len if self.max_model_len is not None else self.context_length


class ModelList(BaseModel):
    """Validated discovery response."""

    data: list[ServedModel]


def api_url(value: str) -> str:
    """Accept a server root or API root, but not credentials or query parameters."""
    try:
        url = TypeAdapter(HttpUrl).validate_python(value.strip())
    except ValidationError:
        raise UserError('Enter a valid HTTP(S) server URL.') from None
    if url.username or url.password or url.query or url.fragment:
        raise ValueError('Use an HTTP(S) server URL without credentials, query, or fragment.')
    root = str(url).rstrip('/')
    return root if root.endswith('/v1') else root + '/v1'


async def discover(
    connection: Connection, *, provider: str = OPENAI, transport: httpx.AsyncBaseTransport | None = None
) -> dict[str, int | None]:
    """Each served model's name and context length; query only the requested endpoint, never across redirects."""
    token = await to_thread.run_sync(partial(resolve_key, token=connection.token), abandon_on_cancel=True)
    if provider == ANTHROPIC:
        # Anthropic's List Models API (https://docs.anthropic.com/en/api/models-list) requires `anthropic-version`
        # and returns 20 models unless asked for up to 1000; later pages (`has_more`) are not fetched.
        headers = {'anthropic-version': '2023-06-01', **({'x-api-key': token} if token else {})}
        params = {'limit': 1000}
    else:
        headers = {'Authorization': f'Bearer {token}'} if token else {}
        params = {}
    async with httpx.AsyncClient(transport=transport, timeout=20, follow_redirects=False, trust_env=False) as client:
        try:
            response = await client.get(f'{api_url(connection.url)}/models', headers=headers, params=params)
            response.raise_for_status()
        except httpx.HTTPError:
            raise UserError('Model discovery failed. Check the server URL, token, and connectivity.') from None
    try:
        served = ModelList.model_validate_json(response.content).data
    except ValidationError:
        raise UserError('The server returned an invalid model list.') from None
    if not served:
        raise UserError('The server returned no models.')
    return {model.id: model.context_window for model in sorted(served, key=lambda model: model.id)}


def save_connection(connection: Connection, *, account: str = OPENAI) -> None:
    """Keep credentials out of command history and SQLite, saving a typed key in `/keys` first; `account` is `PROVIDER@PROFILE` for a profile."""
    if connection.pending_key is not None:
        connection = connection.model_copy(update={'token': connection.pending_key.save(), 'pending_key': None})
    value = connection.model_dump(mode='json')
    if isinstance(connection.token, SecretStr):
        value['token'] = connection.token.get_secret_value()
    save_key_connection(value=json.dumps(value), account=account, token=connection.token)


def model(name: str, *, base_url: str | None = None) -> 'OpenAIChatModel | AnthropicModel':
    """Build a saved connection's model, never with the environment's API keys."""
    ref = parse_model(name)
    provider = DEPRECATED_CONNECTIONS.get(ref.provider, ref.provider)
    if ref.profile is not None:
        setup = f'/login {ref.account}'
    else:
        setup = f'/model add > {provider}' + (f', then use {provider}:{ref.name}' if provider != ref.provider else '')
    raw = load_credentials(account=ref.account)
    if raw is None:
        raise UserError(f'Connect first through {setup}.')
    try:
        connection = Connection.model_validate_json(raw)
    except ValidationError:
        raise UserError(f'Stored connection is invalid. Reconfigure through {setup}.') from None
    key = resolve_key(token=connection.token) or 'not-required'
    if provider == ANTHROPIC:
        if os.environ.get('ANTHROPIC_CUSTOM_HEADERS'):
            # The Anthropic SDK would send them, maybe with another service's token, to this server (#17801).
            raise UserError(f'Unset ANTHROPIC_CUSTOM_HEADERS to use {name}: it would be sent to this server.')
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        class CompatibleProvider(AnthropicProvider):
            """Records the server as itself, so Anthropic's signed thinking and results never cross to or from it."""

            @property
            @override
            def name(self) -> str:
                return ANTHROPIC

            @property
            @override
            def canonical_system(self) -> str:
                return ANTHROPIC

        # The Anthropic SDK adds `/v1` itself; the key placeholder keeps `ANTHROPIC_API_KEY` from being sent.
        root = (base_url or api_url(connection.url)).rstrip('/').removesuffix('/v1')
        return AnthropicModel(ref.name, provider=CompatibleProvider(base_url=root, api_key=key))
    # A deprecated `vllm:` model keeps its provider name, which decides what its saved history sends back, and vLLM's
    # profile. Any other server gets core's OpenAI-compatible defaults, but may serve an open-weight model under a
    # closed model's name, so its chat-template special tokens are still escaped.
    profile = (
        VLLMProvider.model_profile
        if ref.provider in DEPRECATED_CONNECTIONS
        else ModelProfile(may_tokenize_special_tokens_in_content=True)
    )
    openai = RetryingProvider(ref.provider, base_url=base_url or api_url(connection.url), api_key=key, profile=profile)
    return OpenAIChatModel(ref.name, provider=openai)


def choose(names: list[str], provider: str) -> str | None:  # pragma: no cover -- terminal ownership.
    """Pick one discovered model in Termflow."""
    builder = MenuBuilder(f'{provider} models').items([MenuItem(name, value=name) for name in names])
    result = slash_search(builder, footer='Enter select - Esc cancel', key_source=menu_key).run()
    return result.item.value if not result.cancelled and result.item and isinstance(result.item.value, str) else None


def _saved(provider: str) -> str | None:
    """The saved connection, else for `openai-compatible` the one a deprecated `vllm` connection saved."""
    legacy = [old for old, new in DEPRECATED_CONNECTIONS.items() if new == provider]
    return next(filter(None, (load_credentials(account=name) for name in (provider, *legacy))), None)


async def connect(context: CommandContext, provider: str) -> str:
    """Prompt privately, discover models, then persist only after selection."""
    try:
        raw = await to_thread.run_sync(partial(_saved, provider), abandon_on_cancel=True)
        connection = Connection.model_validate_json(raw) if raw else None
    except (ValidationError, UserError):
        connection = None
    if connection is not None:
        action = await run_worker(partial(connection_action, provider))
        if action is None:
            return 'Connection cancelled.'
        if action == 'configure':
            connection = None
    if connection is None:
        connection = await prompt_connection(provider)
    if connection is None:
        return 'Connection cancelled.'
    served = await discover(connection, provider=provider)
    selected = await run_worker(lambda: choose(list(served), provider))
    if selected is None:
        return 'Connection cancelled.'
    await to_thread.run_sync(partial(save_connection, connection, account=provider), abandon_on_cancel=True)
    name = f'{provider}:{selected}'
    if (window := served[selected]) is not None and window > 0:
        await to_thread.run_sync(partial(default_context_window, context.store, name, window), abandon_on_cancel=True)
    return context.set_setting(['model', name])


def default_context_window(store: SettingsStore, model: str, window: int) -> None:
    """Save `window` as `model`'s context window unless `/model settings` already holds one."""
    saved = store.model_settings(model)
    if 'context_window' not in saved:
        store.save_model_settings(model, {**saved, 'context_window': window})


async def prompt_connection(provider: str = OPENAI, *, account: str | None = None) -> Connection | None:
    """Collect the URL without recording it in history, then an optional token from `/keys` or typed.

    A typed token is kept for `save_connection`, which saves it under `account`'s key name (`provider`'s by default).
    """
    prompt: PromptSession[str] = PromptSession()
    try:
        url = api_url(await prompt.prompt_async(f'{provider} server URL: '))
    except (EOFError, KeyboardInterrupt):
        return None
    key = await ask_new_key(
        name=key_name(account or provider), label='Token (optional)', dialogs=command_dialogs(), optional=True
    )
    if key is None:
        return None
    if isinstance(key, TypedKey):
        return Connection(url=url, token=key.value, pending_key=key)
    return Connection(url=url, token=key) if key else Connection(url=url)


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
