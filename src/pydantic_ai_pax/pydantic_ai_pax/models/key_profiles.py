"""Profiles for providers that sign in with an API key or a connection, not a subscription.

`/login openrouter@work` and `/login openai-compatible@lab` save a connection the way `/model add` does, under the
profile's account. `/login openai@work` saves a key (or a `/keys` reference) for any Pydantic AI
provider that takes `api_key`; `openai@work:gpt-5` then runs with it. Models without a profile keep
their existing setup: `/model add` connections, or core's environment variables. Any core model with
a `base_url` or an `api_key` saved in `/model settings` is built here too, with that endpoint and the
named `/keys` entry instead of the environment's.
"""

import inspect
import os
from functools import partial
from typing import Annotated, Protocol, TypeGuard
from urllib.parse import urlsplit

from anyio import to_thread
from pydantic import Field, SecretStr
from rich.console import Console

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.providers import Provider, infer_provider_class
from pydantic_ai_pax.config.api_keys import KeyReference, load_keys, resolve_key
from pydantic_ai_pax.config.credential_store import storage_summary
from pydantic_ai_pax.models import (
    COMPATIBLE,
    CONNECTIONS,
    DEPRECATED_CONNECTIONS,
    LOGINS,
    SignInCancelled,
    claude_code,
    hosted,
)
from pydantic_ai_pax.models.connections import TokenConnection, load_connection, save_token_connection
from pydantic_ai_pax.models.profiles import account, key_name, parse_model
from pydantic_ai_pax.models.resolver import no_endpoint
from pydantic_ai_pax.plugins.menus import Dialogs
from pydantic_ai_pax.ui.menus.dialogs import command_dialogs
from pydantic_ai_pax.ui.menus.key_picker import pick_key


class KeyConnection(TokenConnection):
    """A profile's key: a `/keys` reference, or a key an earlier Pax saved inline at sign-in."""

    token: Annotated[SecretStr, Field(min_length=1)] | KeyReference
    """Required and never empty: an empty key would let the provider fall back to the environment's key."""


URL_ARGUMENTS = {
    'azure': 'azure_endpoint',
    'azure-responses': 'azure_endpoint',
    'xai': 'api_host',
    'litellm': 'api_base',
}
"""Providers whose constructor names its endpoint something other than `base_url`."""

KEY_VARIABLES = {
    'openai-chat': ('OPENAI_API_KEY',),
    'openai-responses': ('OPENAI_API_KEY',),
    'openai-decisions': ('OPENAI_API_KEY',),
    'alibaba': ('ALIBABA_API_KEY', 'DASHSCOPE_API_KEY'),
    'azure': ('AZURE_OPENAI_API_KEY',),
    'azure-responses': ('AZURE_OPENAI_API_KEY',),
    'bedrock': ('AWS_BEARER_TOKEN_BEDROCK',),
    'bedrock-mantle': ('AWS_BEARER_TOKEN_BEDROCK',),
    'cloudflare': ('CLOUDFLARE_API_TOKEN',),
    'cloudflare-decisions': ('CLOUDFLARE_API_TOKEN',),
    'cohere': ('CO_API_KEY',),
    'google': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'google-decisions': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'google-interactions': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'google-cloud': (),  # Application Default Credentials win over its key variables.
    'litellm': (),  # LiteLLM reads the key of the provider it routes to.
    'heroku': ('HEROKU_INFERENCE_KEY',),
    'huggingface': ('HF_TOKEN',),
    'openrouter-decisions': ('OPENROUTER_API_KEY',),
    'vercel': ('VERCEL_AI_GATEWAY_API_KEY', 'VERCEL_OIDC_TOKEN'),
    'voyageai': ('VOYAGE_API_KEY',),
}
"""Providers whose API key variables are not just `PROVIDER_API_KEY`."""

KEYED_ELSEWHERE = LOGINS
"""Providers Pax builds from a Claude Code, GitHub Copilot or Codex sign-in, never a model's `api_key`."""


class KeyedProvider(Protocol):
    """A provider class that can be built from string options, such as an API key alone."""

    def __call__(self, **options: str) -> hosted.InferenceProvider:
        """Build the provider."""
        ...


def _accepts(provider_class: type[Provider[object]], *options: str) -> TypeGuard[KeyedProvider]:
    # `__init__`, as the signature of a `@deprecated` class is its wrapped `__new__` before Python 3.13.
    return inspect.signature(provider_class.__init__).parameters.keys() >= set(options)


def keyed_provider(provider: str, *options: str) -> KeyedProvider | None:
    """The class Pydantic AI runs `provider:` models with, when it accepts `options`, by default `api_key`.

    A known provider whose SDK is missing raises core's `ImportError`, which names the extra to install.
    """
    if provider in hosted.ENDPOINTS:
        return partial(hosted.provider, provider)
    try:
        provider_class = infer_provider_class(provider)
    except ValueError:
        return None
    return provider_class if _accepts(provider_class, *(options or ('api_key',))) else None


def supports(provider: str, *, profile: str | None) -> bool:
    """Whether `/login PROVIDER[@PROFILE]` is handled here; core providers need a profile."""
    return (
        provider in CONNECTIONS
        or provider in hosted.ENDPOINTS
        or (profile is not None and keyed_provider(provider) is not None)
    )


async def login(*, provider: str, profile: str | None, console: Console, dialogs: Dialogs | None = None) -> str:
    """Ask for the connection or key privately and save it under the profile's account.

    With `dialogs`, the key is a `/keys` entry, picked or typed there and saved under a name
    such as `OPENAI_WORK`; a connection is set up in the terminal only, printing through `console`.
    """
    name = account(provider, profile)
    if provider in CONNECTIONS:
        if dialogs is not None:
            raise ValueError(f'Connect {name} in the terminal: /login {name}.')
        saved = await _connect(provider=provider, name=name, console=console)
    else:
        # Build it before saving, so a provider that also needs an endpoint or region leaves nothing in `/keys`.
        token = await pick_key(
            name=key_name(name),
            label=f'{provider} API key for {name}',
            dialogs=dialogs or command_dialogs(),
            check=lambda value: _checked_provider(provider=provider, name=name, token=SecretStr(value)),
        )
        if token == '':
            raise ValueError(f'An API key is required for {name}.')
        saved = token is not None and await _save_token(name=name, token=token)
    if not saved:
        return SignInCancelled('Sign-in cancelled.')
    storage = await to_thread.run_sync(partial(storage_summary, account=name))
    return f'{name} connected. {storage} Use {name}:MODEL.'


async def _connect(*, provider: str, name: str, console: Console) -> bool:
    if provider == 'openrouter':
        from pydantic_ai_pax.models import openrouter

        connection = await openrouter.prompt_connection(console=console, account=name)
        if connection is None:
            return False
        await to_thread.run_sync(partial(save_token_connection, connection, account=name))
        return True
    from pydantic_ai_pax.models import compatible

    server = await compatible.prompt_connection(DEPRECATED_CONNECTIONS.get(provider, provider), account=name)
    if server is None:
        return False
    await to_thread.run_sync(partial(save_token_connection, server, account=name))
    return True


async def _save_token(*, name: str, token: KeyReference) -> bool:
    await to_thread.run_sync(partial(save_token_connection, KeyConnection(token=token), account=name))
    return True


def model(name: str, *, base_url: str | None = None, api_key: str | None = None) -> Model:
    """Build a core provider's model with a saved key and `base_url` instead of the environment's.

    `api_key` names the `/keys` entry saved for the model, which wins over the profile's own key.
    """
    ref = parse_model(name)
    key = None if api_key is None else saved_key(api_key)
    if ref.profile is None and (ref.provider not in hosted.ENDPOINTS or key is not None):
        return hosted.model(name, provider_factory=partial(build_provider, key=key, base_url=base_url))
    if keyed_provider(ref.provider) is None:
        raise _no_profiles(ref.provider)
    if key is not None:
        provider = build_provider(ref.provider, key=key, base_url=base_url)
        return hosted.model(f'{ref.provider}:{ref.name}', provider_factory=lambda _: provider)
    invalid = f'Stored {ref.account} credentials are invalid. Run /login {ref.account}.'
    connection = load_connection(KeyConnection, account=ref.account, invalid=invalid)
    if connection is None:
        if ref.profile is None and ref.provider in hosted.ENDPOINTS:
            return hosted.model(name, provider_factory=partial(build_provider, base_url=base_url))
        raise UserError(f'{ref.account} is not connected. Run /login {ref.account}.')
    provider = build_provider(ref.provider, key=resolve_key(token=connection.token), base_url=base_url)
    return hosted.model(f'{ref.provider}:{ref.name}', provider_factory=lambda _: provider)


def build_provider(provider: str, *, key: str | None = None, base_url: str | None = None) -> hosted.InferenceProvider:
    """The provider core would build for `provider:` models, with `key` and `base_url` instead of the environment's.

    A `gateway/` route goes through core's gateway provider, as `infer_provider` does. Other settings,
    such as an Azure API version, still come from the environment.
    """
    if provider.startswith('gateway/'):
        from pydantic_ai.providers.gateway import gateway_provider

        raise_for_dotenv_logfire_gateway_key(key)
        return gateway_provider(provider.removeprefix('gateway/'), api_key=key, base_url=base_url)
    if provider == 'xai' and base_url is not None:
        base_url = _grpc_host(base_url)
    options = {'api_key': key, _url_argument(provider): base_url}
    options = {name: value for name, value in options.items() if value is not None}
    provider_class = keyed_provider(provider, *options)
    if provider_class is None:
        if base_url is not None and not takes_endpoint(provider):
            raise no_endpoint(provider)
        raise _no_profiles(provider)
    return provider_class(**options)


def takes_endpoint(provider: str) -> bool:
    """Whether `build_provider` can send `provider:` models to a `base_url`, as plugin providers' cannot."""
    if provider == claude_code.ACCOUNT:
        return False
    if provider.startswith('gateway/') or provider in (*COMPATIBLE, *DEPRECATED_CONNECTIONS):
        return True
    try:
        return keyed_provider(provider, _url_argument(provider)) is not None
    except ImportError:  # A known provider; building it reports the missing extra.
        return True


def saved_key(name: str) -> str:
    """The `/keys` entry a model's `api_key` names, failing closed with the model setting as the fix."""
    keys = load_keys()
    if name not in keys:
        raise UserError(f'Saved API key {name} is missing. Restore it in /keys or reset api_key in /model settings.')
    return keys[name].get_secret_value()


def takes_key(provider: str) -> bool:
    """Whether a `/keys` entry saved for a `provider:` model replaces its environment or connection API key."""
    if provider in KEYED_ELSEWHERE:
        return False
    if provider.startswith('gateway/') or provider in CONNECTIONS:
        return True
    try:
        return keyed_provider(provider) is not None
    except ImportError:  # A known provider; building it reports the missing extra.
        return True


def raise_for_dotenv_logfire_gateway_key(explicit_key: str | None) -> None:
    """Raise core's missing-key `UserError` when the only Gateway key would be a dotenv Logfire key Pax must not count.

    That is when a loaded `.env` set `LOGFIRE_BASE_URL` and Pax ignored it, no Gateway variable is set, and no
    explicit key was passed: building the provider would otherwise send a self-hosted Logfire's key to the
    public Gateway. The environment is never changed, so Pax's Logfire tools keep the key.
    """
    if explicit_key:
        return
    from pydantic_ai.providers.gateway import API_KEY_ENV_VARS
    from pydantic_ai_pax.dotenv_loading import logfire_base_url_ignored_from_dotenv

    if any(os.getenv(name) for name in API_KEY_ENV_VARS) or not logfire_base_url_ignored_from_dotenv(os.environ):
        return
    raise UserError(
        'Set the `PYDANTIC_AI_GATEWAY_API_KEY` environment variable (or `LOGFIRE_API_KEY`, for a Logfire API key'
        ' that names a region and has Gateway access, with `LOGFIRE_BASE_URL` not set) or pass it via'
        ' `gateway_provider(..., api_key=...)` to use the Pydantic AI Gateway provider.'
    )


def gateway_api_key_from_env(base_url: str | None = None) -> str | None:
    """The Gateway key in the environment as `gateway_provider()` reads it, without a `.env` Logfire key Pax must not count.

    A `LOGFIRE_API_KEY` that a `.env` loaded while that same file's `LOGFIRE_BASE_URL` was ignored belongs to a
    self-hosted Logfire, so it never counts as a Gateway key in Pax (see `dotenv_loading`); a set Gateway
    variable still decides as in core.
    """
    from pydantic_ai.providers.gateway import API_KEY_ENV_VARS, api_key_from_env
    from pydantic_ai_pax.dotenv_loading import logfire_base_url_ignored_from_dotenv

    if logfire_base_url_ignored_from_dotenv(os.environ) and not any(os.getenv(name) for name in API_KEY_ENV_VARS):
        return None
    return api_key_from_env(base_url)


def key_variables(provider: str) -> tuple[str, ...]:
    """The environment variables core reads `provider`'s API key from, in the order it reads them."""
    if provider.startswith('gateway/'):
        return ('PYDANTIC_AI_GATEWAY_API_KEY', 'PAIG_API_KEY', 'LOGFIRE_API_KEY')
    if provider in hosted.ENDPOINTS:
        return (hosted.key_variable(provider),)
    return KEY_VARIABLES.get(provider, (f'{provider.upper().replace("-", "_")}_API_KEY',))


def _grpc_host(base_url: str) -> str:
    """The `host:port` of an `https://` URL, for xAI's `api_host`, as its SDK connects over gRPC with TLS."""
    url = urlsplit(base_url)
    if not url.netloc:
        return base_url
    if url.scheme != 'https' or url.path.strip('/') or url.username or url.password or url.query:
        raise UserError('xai connects over gRPC with TLS, so give base_url as https://HOST[:PORT].')
    return url.netloc


def _url_argument(provider: str) -> str:
    return URL_ARGUMENTS.get(provider, 'base_url')


def _no_profiles(provider: str) -> UserError:
    return UserError(
        f'{provider} has no profiles; only providers that sign in with an API key do. Use {provider}:MODEL.'
    )


def _checked_provider(*, provider: str, name: str, token: SecretStr | KeyReference) -> None:
    try:
        build_provider(provider, key=resolve_key(token=token))
    except (UserError, ValueError) as exc:
        raise UserError(f'{name} was not saved: {exc}') from None
