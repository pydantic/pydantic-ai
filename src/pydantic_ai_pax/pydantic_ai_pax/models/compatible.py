"""Connect to a trusted server with an OpenAI- or Anthropic-compatible API, such as vLLM, and list its `/v1/models`."""

import os
from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, cast, get_args

import httpx
import httpx2
from anyio import to_thread
from openai import AsyncOpenAI
from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    JsonValue,
    SecretStr,
    TypeAdapter,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
)
from typing_extensions import override

from pydantic_ai.exceptions import UserError
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles.openai import OpenAIModelProfile, OpenAIReasoningEffort
from pydantic_ai.providers.openai import OpenAIAPIKey
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.providers.vllm import VLLMProvider
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.api_keys import KeyReference, resolve_key
from pydantic_ai_pax.config.credential_store import load_credentials
from pydantic_ai_pax.models import COMPATIBLE, DEPRECATED_CONNECTIONS, connections
from pydantic_ai_pax.models.connections import TokenConnection, save_token_connection
from pydantic_ai_pax.models.key_profiles import saved_key
from pydantic_ai_pax.models.profiles import key_name, parse_model
from pydantic_ai_pax.ui.menus.dialogs import command_dialogs
from pydantic_ai_pax.ui.menus.key_picker import TypedKey, ask_new_key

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


class Connection(TokenConnection):
    """Saved server connection; its token is optional."""

    url: str
    token: SecretStr | KeyReference = Field(default_factory=lambda: SecretStr(''))


class Reasoning(BaseModel):
    """The `reasoning` block a server declares beside a model, when it declares one (Basalt does)."""

    supported_efforts: list[str] = Field(default_factory=list)
    """The reasoning effort values the server accepts, in its own vocabulary."""
    default_effort: str | None = None
    """The effort the server applies when a request names none."""


class ServedModel(connections.ServedModel):
    """One OpenAI-compatible discovery result, with its context length when the server gives one."""

    max_model_len: int | None = None
    """The context length vLLM serves the model with; LoRA cards and other servers omit it."""
    context_length: int | None = None
    """The context length OpenAI-compatible proxies and gateways advertise when `max_model_len` is omitted."""
    reasoning: Reasoning | None = None
    """The server's declared reasoning support, dropped when the block does not validate."""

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

    @field_validator('reasoning', mode='wrap')
    @classmethod
    def optional_reasoning(cls, value: object, handler: ValidatorFunctionWrapHandler) -> Reasoning | None:
        """Drop a `reasoning` block that does not validate instead of rejecting the model list."""
        try:
            return handler(value)
        except ValidationError:
            return None

    @property
    def context_window(self) -> int | None:
        """The advertised context window: vLLM's `max_model_len`, falling back to `context_length`."""
        return self.max_model_len if self.max_model_len is not None else self.context_length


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
) -> dict[str, ServedModel]:
    """Each served model with what the server declared about it.

    Query only the requested endpoint, never across redirects.
    """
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
        served = connections.ModelList[ServedModel].model_validate_json(response.content).data
    except ValidationError:
        raise UserError('The server returned an invalid model list.') from None
    if not served:
        raise UserError('The server returned no models.')
    return {model.id: model for model in sorted(served, key=lambda model: model.id)}


_KNOWN_EFFORTS = frozenset(get_args(OpenAIReasoningEffort))
"""The reasoning effort values core's profile accepts; a server declaring anything else cannot have it pinned."""


def declared_defaults(served: ServedModel) -> dict[str, JsonValue]:
    """What the server declared about `served`, as `/model settings` defaults: its context window and efforts."""
    declared: dict[str, JsonValue] = {}
    if (window := served.context_window) is not None and window > 0:
        declared['context_window'] = window
    if served.reasoning is not None:
        efforts = _KNOWN_EFFORTS.intersection(served.reasoning.supported_efforts)
        if efforts:
            declared['reasoning_efforts'] = sorted(efforts)
    return declared


def _url_problem(value: str) -> str | None:
    try:
        api_url(value)
    except (UserError, ValueError) as exc:
        return str(exc)
    return None


def _declared_profile(reasoning_efforts: Sequence[str] | None) -> OpenAIModelProfile:
    """Core's OpenAI-compatible defaults, pinned to `reasoning_efforts` when the server declared any."""
    profile: OpenAIModelProfile = {'may_tokenize_special_tokens_in_content': True}
    if reasoning_efforts:
        pinned = _KNOWN_EFFORTS.intersection(reasoning_efforts)
        if pinned:
            profile['openai_reasoning_efforts'] = cast('frozenset[OpenAIReasoningEffort]', pinned)
    return profile


def model(
    name: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    reasoning_efforts: Sequence[str] | None = None,
) -> 'OpenAIChatModel | AnthropicModel':
    """Build a saved connection's model, never with the environment's API keys.

    `api_key` names a `/keys` entry saved in `/model settings`, overriding the connection's token.
    `reasoning_efforts` are the efforts the server declared at connect time, saved as its defaults; pinning
    them lets core clamp `thinking` to the server's own vocabulary instead of its static map.
    """
    ref = parse_model(name)
    provider = DEPRECATED_CONNECTIONS.get(ref.provider, ref.provider)
    override_key = None if api_key is None else saved_key(api_key)
    if override_key is not None and base_url is not None:
        key = override_key
        endpoint = base_url
    else:
        if ref.profile is not None:
            setup = f'/login {ref.account}'
        else:
            setup = f'/model add > {provider}' + (
                f', then use {provider}:{ref.name}' if provider != ref.provider else ''
            )
        connection = connections.saved_connection(Connection, account=ref.account, setup=setup)
        key = override_key if override_key is not None else (resolve_key(token=connection.token) or 'not-required')
        endpoint = base_url or api_url(connection.url)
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
        root = endpoint.rstrip('/').removesuffix('/v1')
        return AnthropicModel(ref.name, provider=CompatibleProvider(base_url=root, api_key=key))
    # A deprecated `vllm:` model keeps its provider name, which decides what its saved history sends back, and vLLM's
    # profile. Any other server gets core's OpenAI-compatible defaults, but may serve an open-weight model under a
    # closed model's name, so its chat-template special tokens are still escaped. A server that declared its
    # reasoning efforts also pins them, so core clamps `thinking` to the server's own vocabulary.
    profile = (
        VLLMProvider.model_profile if ref.provider in DEPRECATED_CONNECTIONS else _declared_profile(reasoning_efforts)
    )
    openai = RetryingProvider(ref.provider, base_url=endpoint, api_key=key, profile=profile)
    return OpenAIChatModel(ref.name, provider=openai)


def _saved(provider: str) -> Connection | None:
    """The saved connection, else for `openai-compatible` the one a deprecated `vllm` connection saved."""
    legacy = [old for old, new in DEPRECATED_CONNECTIONS.items() if new == provider]
    raw = next(filter(None, (load_credentials(account=name) for name in (provider, *legacy))), None)
    return Connection.model_validate_json(raw) if raw else None


async def connect(context: CommandContext, provider: str) -> str:
    """Prompt privately, discover models, then persist only after selection."""
    return await connections.run_connect_flow(
        context,
        provider=provider,
        label=provider,
        saved=partial(_saved, provider),
        prompt=partial(prompt_connection, provider),
        discover=partial(discover, provider=provider),
        declare=declared_defaults,
        save=partial(save_token_connection, account=provider),
    )


async def prompt_connection(provider: str = OPENAI, *, account: str | None = None) -> Connection | None:
    """Collect the URL without recording it in history, then an optional token from `/keys` or typed.

    A typed token is kept for `save_token_connection`, which saves it under `account`'s key name (`provider`'s by
    default).
    """
    dialogs = command_dialogs()
    raw_url = await dialogs.text(
        title=f'{provider} server URL',
        label='Server URL',
        placeholder='https://... or http://localhost:8000',
        check=_url_problem,
    )
    if raw_url is None:
        return None
    url = api_url(raw_url)
    key = await ask_new_key(
        name=key_name(account or provider), label='Token (optional)', dialogs=dialogs, optional=True
    )
    if key is None:
        return None
    if isinstance(key, TypedKey):
        return Connection(url=url, token=key.value, pending_key=key)
    return Connection(url=url, token=key) if key else Connection(url=url)
